#include "matrix.hpp"
#include <stdexcept>
#include <cmath>
#include <algorithm>
#include <iostream>
#include <iomanip>

bool Matrix::RUNTIME_CHECKS = false; // default: off

Matrix::Matrix(int rows, int cols) : rows_(rows), cols_(cols)
{
    alloc_space();
    std::fill(data_.begin(), data_.end(), 0.0);
}

Matrix::Matrix(int rows, int cols, double val) : rows_(rows), cols_(cols)
{
    alloc_space();
    std::fill(data_.begin(), data_.end(), val);
}

Matrix::Matrix() : rows_(1), cols_(1)
{
    alloc_space();
    data_[0] = 0.0;
}

Matrix::Matrix(const Matrix& m) : rows_(m.rows_), cols_(m.cols_), data_(m.data_) {}

Matrix& Matrix::operator=(const Matrix& m)
{
    if (this == &m) return *this;
    rows_ = m.rows_;
    cols_ = m.cols_;
    data_ = m.data_;
    check_invalid();
    return *this;
}

Matrix Matrix::operator()(int x1, int x2, int y1, int y2)
{
    Matrix ret(x2 - x1 + 1, y2 - y1 + 1);
    for (int i = x1; i <= x2; ++i)
        for (int j = y1; j <= y2; ++j)
            ret(i - x1, j - y1) = (*this)(i, j);
    ret.check_invalid();
    return ret;
}

//  Helper inline for broadcasting 
static inline bool same_shape(const Matrix& a, const Matrix& b) {
    return (a.rows_ == b.rows_ && a.cols_ == b.cols_);
}

//  Compound Operators 

Matrix& Matrix::operator+=(const Matrix& m)
{
    if (same_shape(*this, m)) {
        for (int i = 0; i < data_.size(); ++i)
            data_[i] += m.data_[i];
    }
    else if (rows_ == m.rows_ && m.cols_ == 1) { // column broadcast
        for (int i = 0; i < rows_; ++i) {
            double val = m(i, 0);
            for (int j = 0; j < cols_; ++j)
                (*this)(i, j) += val;
        }
    }
    else if (m.rows_ == 1 && cols_ == m.cols_) { // row broadcast
        for (int j = 0; j < cols_; ++j) {
            double val = m(0, j);
            for (int i = 0; i < rows_; ++i)
                (*this)(i, j) += val;
        }
    }
    else throw std::runtime_error("Matrix shape mismatch in operator+=");

    check_invalid();
    return *this;
}

Matrix& Matrix::operator-=(const Matrix& m)
{
    if (same_shape(*this, m)) {
        for (int i = 0; i < data_.size(); ++i)
            data_[i] -= m.data_[i];
    }
    else if (rows_ == m.rows_ && m.cols_ == 1) { // column broadcast
        for (int i = 0; i < rows_; ++i) {
            double val = m(i, 0);
            for (int j = 0; j < cols_; ++j)
                (*this)(i, j) -= val;
        }
    }
    else if (m.rows_ == 1 && cols_ == m.cols_) { // row broadcast
        for (int j = 0; j < cols_; ++j) {
            double val = m(0, j);
            for (int i = 0; i < rows_; ++i)
                (*this)(i, j) -= val;
        }
    }
    else throw std::runtime_error("Matrix shape mismatch in operator-=");

    check_invalid();
    return *this;
}

Matrix& Matrix::operator*=(const Matrix& m)
{
    // matrix multiplication
    if (cols_ == m.rows_) {
        Matrix temp(rows_, m.cols_);
        const int Arows = rows_, Acols = cols_, Bcols = m.cols_;
        const double* A = data_.data();
        const double* B = m.data_.data();
        double* C = temp.data_.data();

        // cache-optimized triple loop
        for (int i = 0; i < Arows; ++i) {
            for (int k = 0; k < Acols; ++k) {
                double a_val = A[i * Acols + k];
                const double* Bk = &B[k * Bcols];
                double* Ci = &C[i * Bcols];
                for (int j = 0; j < Bcols; ++j)
                    Ci[j] += a_val * Bk[j];
            }
        }

        *this = std::move(temp);
    }
    else throw std::runtime_error("Matrix shape mismatch in operator*=");

    check_invalid();
    return *this;
}

Matrix& Matrix::operator*=(double num)
{
    for (double& v : data_) v *= num;
    check_invalid();
    return *this;
}

Matrix& Matrix::operator/=(double num)
{
    if (num == 0.0) throw std::runtime_error("Division by zero in operator/=");
    const double inv = 1.0 / num;
    for (double& v : data_) v *= inv;
    check_invalid();
    return *this;
}

Matrix& Matrix::operator/=(const Matrix& m)
{
    if (same_shape(*this, m)) {
        for (int i = 0; i < data_.size(); ++i)
            data_[i] /= m.data_[i];
    }
    else if (m.rows_ == 1 && m.cols_ == cols_) { // row broadcast
        for (int j = 0; j < cols_; ++j) {
            double val = m(0, j);
            for (int i = 0; i < rows_; ++i)
                (*this)(i, j) /= val;
        }
    }
    else if (m.rows_ == rows_ && m.cols_ == 1) { // column broadcast
        for (int i = 0; i < rows_; ++i) {
            double val = m(i, 0);
            for (int j = 0; j < cols_; ++j)
                (*this)(i, j) /= val;
        }
    }
    else throw std::runtime_error("Matrix shapes not compatible for division");

    check_invalid();
    return *this;
}

//  Transpose 

Matrix Matrix::transpose() const
{
    Matrix ret(cols_, rows_);
    for (int i = 0; i < rows_; ++i)
        for (int j = 0; j < cols_; ++j)
            ret(j, i) = (*this)(i, j);
    ret.check_invalid();
    return ret;
}

void Matrix::T()
{
    *this = transpose();
    check_invalid();
}

//  Math helpers 

double Matrix::dot_product(Matrix& a, Matrix& b)
{
    if (a.rows_ != b.rows_ || a.cols_ != 1 || b.cols_ != 1)
        throw std::runtime_error("Shape mismatch in dot_product");
    double sum = 0.0;
    for (int i = 0; i < a.rows_; ++i)
        sum += a(i, 0) * b(i, 0);
    return sum;
}

Matrix Matrix::multiply(Matrix& a)
{
    Matrix ret(rows_, cols_);
    if (same_shape(*this, a)) {
        for (int i = 0; i < data_.size(); ++i)
            ret.data_[i] = data_[i] * a.data_[i];
    }
    else if (rows_ == a.rows_ && a.cols_ == 1) { // column broadcast
        for (int i = 0; i < rows_; ++i) {
            double val = a(i, 0);
            for (int j = 0; j < cols_; ++j)
                ret(i, j) = (*this)(i, j) * val;
        }
    }
    else if (a.rows_ == 1 && cols_ == a.cols_) { // row broadcast
        for (int j = 0; j < cols_; ++j) {
            double val = a(0, j);
            for (int i = 0; i < rows_; ++i)
                ret(i, j) = (*this)(i, j) * val;
        }
    }
    else throw std::runtime_error("Matrix shape mismatch in multiply");

    ret.check_invalid();
    return ret;
}

double Matrix::min() const
{
    return *std::min_element(data_.begin(), data_.end());
}

double Matrix::max() const
{
    return *std::max_element(data_.begin(), data_.end());
}

Matrix Matrix::sqrt() const
{
    Matrix ret(rows_, cols_);
    for (int i = 0; i < data_.size(); ++i) {
        double v = data_[i];
        if (v < 0.0)
            throw std::runtime_error("Matrix::sqrt() - negative value encountered");
        ret.data_[i] = std::sqrt(v);
    }
    return ret;
}

void Matrix::print() const
{
    for (int i = 0; i < rows_; ++i)
    {
        for (int j = 0; j < cols_; ++j)
            std::cout << std::fixed << std::setprecision(2) << (*this)(i, j) << "  ";
        std::cout << "\n";
    }    
}

//  Internal memory mgmt 
void Matrix::alloc_space()
{
    alloc_space(rows_, cols_);
}

//  Non-member ops 
Matrix operator+(const Matrix& m1, const Matrix& m2) { return Matrix(m1) += m2; }
Matrix operator-(const Matrix& m1, const Matrix& m2) { return Matrix(m1) -= m2; }
Matrix operator*(const Matrix& m1, const Matrix& m2) { return Matrix(m1) *= m2; }

Matrix operator+(const Matrix& m, double num) { return Matrix(m) += Matrix(m.rows_, m.cols_, num); }
Matrix operator+(double num, const Matrix& m) { return m + num; }

Matrix operator-(const Matrix& m, double num) { return Matrix(m) -= Matrix(m.rows_, m.cols_, num); }
Matrix operator-(double num, const Matrix& m) { return (-1.0 * (m - num)); }

Matrix operator*(const Matrix& m, double num) { return Matrix(m) *= num; }
Matrix operator*(double num, const Matrix& m) { return m * num; }

Matrix operator/(const Matrix& m, double num) { return Matrix(m) /= num; }
Matrix operator/(const Matrix& m1, const Matrix& m2) { return Matrix(m1) /= m2; }
