#pragma once
#include "matrix.hpp"
#include <vector>
#include <fstream>
#include <sstream>
#include <string>
#include <stdexcept>

class Dataset
{
public:
    Matrix m_X;	//inputs	
    Matrix m_Y;	//targets
    std::vector<double> m_min = { 0.0, 0.0 };
    std::vector<double> m_max = { 1.0, 1.0 };
    std::vector<std::vector<double> > m_std;
    std::vector<std::vector<double> > m_mean;

    ~Dataset() {}
    Dataset()
    {
        m_X = Matrix(1, 1, 0);
        m_Y = Matrix(1, 1, 0);
    }
    Dataset(Matrix& X, Matrix& Y) : m_X(X), m_Y(Y) {}
    Dataset(Matrix X, Matrix Y) : m_X(X), m_Y(Y) {}

    Dataset(const std::string& file_path, int num_features, int num_targets)
    {
        std::ifstream file(file_path);
        if (!file.is_open()) {
            throw std::runtime_error("Could not open file: " + file_path);
        }

        std::vector<std::vector<double>> data;
        std::string line;

        // Read all rows from CSV
        while (std::getline(file, line)) {
            std::stringstream ss(line);
            std::string value;
            std::vector<double> row;

            while (std::getline(ss, value, ',')) {
                try {
                    row.push_back(std::stod(value));
                }
                catch (...) {
                    throw std::runtime_error("Invalid numeric value in CSV: " + value);
                }
            }

            if (!row.empty())
                data.push_back(row);
        }

        file.close();

        if (data.empty()) {
            throw std::runtime_error("CSV file is empty: " + file_path);
        }

        int n_samples = static_cast<int>(data.size());
        int n_cols = static_cast<int>(data[0].size());

        if (n_cols != num_features + num_targets) {
            throw std::runtime_error("CSV columns (" + std::to_string(n_cols) +
                ") do not match num_features + num_targets (" +
                std::to_string(num_features + num_targets) + ")");
        }

        // Initialize matrices
        m_X = Matrix(num_features, n_samples);
        m_Y = Matrix(num_targets, n_samples);

        // Fill X and Y
        for (int i = 0; i < n_samples; ++i) {
            for (int j = 0; j < num_features; ++j)
                m_X(j, i) = data[i][j]; // features

            for (int j = 0; j < num_targets; ++j)
                m_Y(j, i) = data[i][num_features + j]; // targets
        }

        init_normalization_STD();
    }

    std::vector<Dataset> split(float ratio)
    {
        int num = ratio * m_X.cols_;
        int r = m_X.rows_ - 1;
        int c = m_X.cols_ - 1;

        Dataset train_dataset = Dataset(m_X(0, m_X.rows_ - 1, 0, num - 1), m_Y(0, m_Y.rows_ - 1, 0, num - 1));
        Dataset test_dataset = Dataset(m_X(0, m_X.rows_ - 1, num, m_X.cols_ - 1), m_Y(0, m_Y.rows_ - 1, num, m_Y.cols_ - 1));
        return { train_dataset, test_dataset };
    }

    Matrix normalizeX(double l, double h)
    {
        m_min[0] = m_X.min();
        m_max[0] = m_X.max();

        return l + ((m_X - m_min[0]) * ((h - l) / (m_max[0] - m_min[0])));
    }

    Matrix normalizeY(double l, double h)
    {
        m_min[1] = m_Y.min();
        m_max[1] = m_Y.max();

        return l + ((m_Y - m_min[1]) * ((h - l) / (m_max[1] - m_min[1])));
    }

    // Call this once in Dataset constructor or init function
    void init_normalization_STD()
    {
        m_mean.resize(2); // 0 -> X, 1 -> Y
        m_std.resize(2);

        m_mean[0].resize(m_X.cols_, 0.0);
        m_std[0].resize(m_X.cols_, 0.0);

        m_mean[1].resize(m_Y.cols_, 0.0);
        m_std[1].resize(m_Y.cols_, 0.0);
    }

    // Column-wise normalization for X
    Matrix normalizeX_STD()
    {
        init_normalization_STD(); // make sure m_mean and m_std have correct sizes
        Matrix out(m_X.rows_, m_X.cols_);

        for (int i = 0; i < m_X.rows_; ++i)  // loop over rows = features
        {
            // compute mean for feature i
            double mean = 0.0;
            for (int j = 0; j < m_X.cols_; ++j)
                mean += m_X(i, j);
            mean /= m_X.cols_;
            m_mean[0][i] = mean;

            // compute std for feature i
            double var = 0.0;
            for (int j = 0; j < m_X.cols_; ++j)
                var += (m_X(i, j) - mean) * (m_X(i, j) - mean);
            double stddev = std::sqrt(var / m_X.cols_);
            m_std[0][i] = stddev;

            // normalize
            for (int j = 0; j < m_X.cols_; ++j)
                out(i, j) = (m_X(i, j) - mean) / (stddev + 1e-8);
        }

        return out;
    }


    // Column-wise normalization for Y
    Matrix normalizeY_STD()
    {
        Matrix out(m_Y.rows_, m_Y.cols_);

        for (int i = 0; i < m_Y.rows_; ++i)  // each row = one target feature
        {
            double mean = 0.0;
            for (int j = 0; j < m_Y.cols_; ++j)
                mean += m_Y(i, j);
            mean /= m_Y.cols_;
            m_mean[1][i] = mean;

            double var = 0.0;
            for (int j = 0; j < m_Y.cols_; ++j)
                var += (m_Y(i, j) - mean) * (m_Y(i, j) - mean);
            double stddev = std::sqrt(var / m_Y.cols_);
            m_std[1][i] = stddev;

            for (int j = 0; j < m_Y.cols_; ++j)
                out(i, j) = (m_Y(i, j) - mean) / (stddev + 1e-8);
        }

        return out;
    }


    // Denormalize X
    Matrix denormalizeX_STD(const Matrix& normalized)
    {
        Matrix out(normalized.rows_, normalized.cols_);

        for (int i = 0; i < normalized.rows_; ++i)  // loop over features
        {
            double mean = m_mean[0][i];
            double stddev = m_std[0][i];

            for (int j = 0; j < normalized.cols_; ++j)
                out(i, j) = normalized(i, j) * stddev + mean;
        }

        return out;
    }


    // Denormalize Y
    Matrix denormalizeY_STD(const Matrix& normalized)
    {
        Matrix out(normalized.rows_, normalized.cols_);

        for (int i = 0; i < normalized.rows_; ++i)  // loop over target features
        {
            double mean = m_mean[1][i];
            double stddev = m_std[1][i];

            for (int j = 0; j < normalized.cols_; ++j)
                out(i, j) = normalized(i, j) * stddev + mean;
        }

        return out;
    }


};