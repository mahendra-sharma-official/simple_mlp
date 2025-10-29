#pragma once
#include <iostream>
#include <stdexcept>
#include <vector>
#include <cmath> // for isnan, isinf

class Matrix
{
public:
    //  Constructors 
    Matrix(int rows, int cols);
    Matrix(int rows, int cols, double value);
    Matrix();
    ~Matrix() = default;
    Matrix(const Matrix&);

    Matrix& operator=(const Matrix&);

    //  Element access 
    inline double& operator()(int x, int y)
    {
        if (x < 0 || x >= rows_ || y < 0 || y >= cols_)
            throw std::out_of_range("Matrix() index out of bounds");
        return data_[x * cols_ + y];
    }

    inline const double& operator()(int x, int y) const
    {
        if (x < 0 || x >= rows_ || y < 0 || y >= cols_)
            throw std::out_of_range("Matrix() index out of bounds");
        return data_[x * cols_ + y];
    }

    //  Submatrix 
    Matrix operator()(int x1, int x2, int y1, int y2); // submatrix inclusive

    //  Operators 
    Matrix& operator+=(const Matrix&);
    Matrix& operator-=(const Matrix&);
    Matrix& operator*=(const Matrix&);
    Matrix& operator*=(double);
    Matrix& operator/=(double);
    Matrix& operator/=(const Matrix&);

    //  Basic matrix operations 
    Matrix transpose() const;
    void T();

    //  Mathematical utilities 
    static double dot_product(Matrix&, Matrix&);
    Matrix multiply(Matrix&);
    double max() const;
    double min() const;
    Matrix sqrt() const;

    // Extra utilities
    void print() const;

    //  Template constructor (with generator function) 
    template <typename Func>
    inline Matrix(int rows, int cols, Func func, double a, double b)
        : rows_(rows), cols_(cols), data_(rows* cols)
    {
        for (int i = 0; i < rows_; ++i)
            for (int j = 0; j < cols_; ++j)
                (*this)(i, j) = func(a, b);
    }

    //  Members 
    int rows_{ 0 }, cols_{ 0 };
    std::vector<double> data_;

    static bool RUNTIME_CHECKS;

    //  Runtime validation 
    inline void check_invalid() const
    {
        if (!RUNTIME_CHECKS)
            return;

        for (double v : data_)
            if (std::isnan(v) || std::isinf(v))
                throw std::runtime_error("Matrix contains NaN or Inf");
    }

private:
    void alloc_space();
    inline void alloc_space(int rows, int cols)
    {
        data_.clear();
        data_.assign(rows * cols, 0.0);
        rows_ = rows;
        cols_ = cols;
    }
};

//  Non-member operators 
Matrix operator+(double, const Matrix&);
Matrix operator+(const Matrix&, double);
Matrix operator-(double, const Matrix&);
Matrix operator-(const Matrix&, double);
Matrix operator+(const Matrix&, const Matrix&);
Matrix operator-(const Matrix&, const Matrix&);
Matrix operator*(const Matrix&, const Matrix&);
Matrix operator*(const Matrix&, double);
Matrix operator*(double, const Matrix&);
Matrix operator/(const Matrix&, double);
Matrix operator/(const Matrix&, const Matrix&);
