#pragma once
#include "matrix.hpp" 
#include <cmath>

class Activation_Function
{
public:
    virtual Matrix f(Matrix& x) = 0;
    virtual Matrix df(Matrix& x) = 0;
    virtual ~Activation_Function() = default;
};

class Loss_Function
{
public:
    virtual Matrix f(Matrix& x, Matrix& y) = 0;
    virtual Matrix df(Matrix& x, Matrix& y) = 0;
    virtual double  mean_loss(Matrix& x, Matrix& y) { return 0.0; }
    virtual ~Loss_Function() = default;
};

// Activation Activation_Functions 
class ReLU : public Activation_Function
{
public:
    Matrix f(Matrix& x)  override
    {
        Matrix out = x;
        for (int i = 0; i < x.rows_; ++i)
            for (int j = 0; j < x.cols_; ++j)
                out(i, j) = (x(i, j) > 0.0) ? x(i, j) : 0.0;
        return out;
    }

    Matrix df(Matrix& x)  override
    {
        Matrix out = x;
        for (int i = 0; i < x.rows_; ++i)
            for (int j = 0; j < x.cols_; ++j)
                out(i, j) = (x(i, j) > 0) ? 1.0 : 0.0;
        return out;
    }
};

class LeakyReLU : public Activation_Function
{
public:
    Matrix f(Matrix& x)  override
    {
        Matrix out = x;
        for (int i = 0; i < x.rows_; ++i)
            for (int j = 0; j < x.cols_; ++j)
                out(i, j) = (x(i, j) > 0.0) ? x(i, j) : 0.01 * x(i, j);
        return out;
    }

    Matrix df(Matrix& x)  override
    {
        Matrix out = x;
        for (int i = 0; i < x.rows_; ++i)
            for (int j = 0; j < x.cols_; ++j)
                out(i, j) = (x(i, j) > 0) ? 1.0 : 0.01;
        return out;
    }
};

class Linear : public Activation_Function
{
public:
    Matrix f(Matrix& x)  override
    {
        Matrix out(x);
        return out;
    }

    Matrix df(Matrix& x)  override
    {
        return Matrix(x.rows_, x.cols_, 1.0);
    }
};

class Sigmoid : public Activation_Function
{
public:
    Matrix f(Matrix& x)  override
    {
        Matrix out = x;
        for (int i = 0; i < x.rows_; ++i)
            for (int j = 0; j < x.cols_; ++j)
                out(i, j) = 1.0 / (1.0 + std::exp(-x(i, j)));
        return out;
    }

    Matrix df(Matrix& x)  override
    {
        Matrix s = f(x); // sigmoid output
        Matrix temp = (s * -1) + 1;
        return s.multiply(temp); // elementwise multiplication
    }
};

//  Loss Activation_Functions 
class MSELoss : public Loss_Function
{
public:
    // x = predicted, y = true
    Matrix f(Matrix& x, Matrix& y)
    {
        Matrix diff = x - y;
        return (diff.multiply(diff)) * (1.0 / (diff.rows_ * diff.cols_)); // mean squared error
    }

    Matrix df(Matrix& x, Matrix& y)
    {
        return (x - y) * (2.0 / (x.rows_ * x.cols_));
    }

    double mean_loss(Matrix& x, Matrix& y)
    {
        Matrix loss_matrix = f(x, y); // stores mean squared value (elementwise)
        // (1, r) * (r, c) * (c, 1) => (1,1)
        return (Matrix(1, loss_matrix.rows_, 1.0) * loss_matrix * Matrix(loss_matrix.cols_, 1, 1.0)) (0, 0);
    }
};

class CrossEntropyLoss : public Loss_Function
{
public:
    // x = predicted probabilities, y = one-hot labels
    Matrix f(Matrix& x, Matrix& y)
    {
        Matrix out = x;
        for (int i = 0; i < x.rows_; ++i)
            for (int j = 0; j < x.cols_; ++j)
                out(i, j) = -y(i, j) * std::log(x(i, j) + 1e-12); // small epsilon to avoid log(0)
        return out;
    }

    Matrix df(Matrix& x, Matrix& y)
    {
        Matrix out = x;
        for (int i = 0; i < x.rows_; ++i)
            for (int j = 0; j < x.cols_; ++j)
                out(i, j) = -(y(i, j) / (x(i, j) + 1e-12));
        return out;
    }

    double mean_loss(Matrix& x, Matrix& y)
    {
        Matrix loss_matrix = f(x, y); // stores mean squared value (elementwise)
        // (1, r) * (r, c) * (c, 1) => (1,1)
        return (Matrix(1, loss_matrix.rows_, 1.0) * loss_matrix * Matrix(loss_matrix.cols_, 1, 1.0)) (0, 0);
    }
};


enum Optimizer
{
    NONE = 0,
    SGD_MOMENTUM = 1,
    ADAM = 2
};