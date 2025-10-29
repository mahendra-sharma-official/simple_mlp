#include "simple_mlp.hpp"
#include <time.h>
#include <iostream>
#include <fstream>

using namespace std;

Simple_MLP::Simple_MLP(vector<int>& layer_sizes, vector<Activation_Function* >& activations, Loss_Function*& loss_func)
    :m_layer_sizes(layer_sizes), m_activations(activations), m_loss_func(loss_func)
{
    FRand rng;
    double l1 = -0.1, l2 = 0.1;
    auto rng_func = [&rng](double l1, double l2) {return rng.get_double(l1, l2); };

    for (int i = 0; i < m_layer_sizes.size() - 1; ++i)
    {
        m_weights.emplace_back(m_layer_sizes[i + 1], m_layer_sizes[i], rng_func, l1, l2);
        m_biases.emplace_back(m_layer_sizes[i + 1], 1, 0);

        m_grad_w.emplace_back(m_layer_sizes[i + 1], m_layer_sizes[i], 0);
        m_grad_b.emplace_back(m_layer_sizes[i + 1], 1, 0);
    }

    m_cache_A.clear();
    m_cache_Z.clear();
}

void Simple_MLP::forward(Matrix& x)
{
    m_cache_A.clear();
    m_cache_Z.clear();
    m_cache_A.push_back(x);
    m_cache_Z.push_back(x);

    Matrix X = x;
    for (int i = 0; i < m_layer_sizes.size() - 1; ++i)
    {
        Matrix z = m_weights[i] * X + m_biases[i];	// (n_l_next, n_l) * (n_l, n_b) + (n_l_next, 1)	[bias will broadcast colum wise]
        Matrix a = i < m_layer_sizes.size() - 2 ? m_activations[0]->f(z) : m_activations[1]->f(z);	// (n_l_next, n_b)
        X = a;

        m_cache_Z.push_back(z);
        m_cache_A.push_back(a);
    }
}

void Simple_MLP::backprop(Matrix& y)
{
    int L = m_layer_sizes.size() - 1;
    int batch_size = y.cols_;

    Matrix dl_da = m_loss_func->df(m_cache_A[L], y);	// (n_o, n_b)  
    Matrix temp(batch_size, 1, 1.0);	// (n_b, 1) [to do row wise sum by matrix mul]

    for (int i = L - 1; i >= 0; --i)
    {
        Matrix da_dz = (i < L - 1) ? m_activations[0]->df(m_cache_Z[i + 1]) : m_activations[1]->df(m_cache_Z[i + 1]);	// (n_l, n_b)  
        Matrix dl_dz = dl_da.multiply(da_dz);	//  (n_l, n_b) * (n_l, n_b) => (n_l, n_b)      [elementwise multiplication]	

        Matrix dl_dw = dl_dz * m_cache_A[i].transpose();	// (n_l, n_b) * (n_l_prev, n_b).T => (n_l, n_l_prev)
        Matrix dl_db = dl_dz * temp;	// (n_l, n_b) * (n_b, 1) => (n_l, 1)	

        dl_da = m_weights[i].transpose() * dl_dz; //	(n_l, n_l_prev).T * (n_l, n_b) => (n_l_prev, n_b)

        m_grad_w[i] = dl_dw;
        m_grad_b[i] = dl_db;
    }

}

void Simple_MLP::update(double lr)
{
    if (m_optimizer_type == NONE)
    {
        // Plain SGD
        for (int i = 0; i < m_weights.size(); ++i)
        {
            m_weights[i] -= (m_grad_w[i] * lr);
            m_biases[i] -= (m_grad_b[i] * lr);
        }
    }
    else if (m_optimizer_type == SGD_MOMENTUM)
    {
        for (int i = 0; i < m_weights.size(); ++i)
        {
            m_vel_w[i] = (m_vel_w[i] * m_momentum) - (m_grad_w[i] * lr);
            m_vel_b[i] = (m_vel_b[i] * m_momentum) - (m_grad_b[i] * lr);

            m_weights[i] += m_vel_w[i];
            m_biases[i] += m_vel_b[i];
        }
    }
    else if (m_optimizer_type == ADAM)
    {
        m_timestep += 1.0;

        for (int i = 0; i < m_weights.size(); ++i)
        {
            // Update biased first moment
            m_m_w[i] = (m_m_w[i] * m_beta1) + (m_grad_w[i] * (1.0 - m_beta1));
            m_m_b[i] = (m_m_b[i] * m_beta1) + (m_grad_b[i] * (1.0 - m_beta1));

            // Update biased second moment using elementwise multiply
            m_v_w[i] = (m_v_w[i] * m_beta2) + (m_grad_w[i].multiply(m_grad_w[i]) * (1.0 - m_beta2));
            m_v_b[i] = (m_v_b[i] * m_beta2) + (m_grad_b[i].multiply(m_grad_b[i]) * (1.0 - m_beta2));

            // Bias-corrected learning rate
            double lr_t = lr * (std::sqrt(1.0 - std::pow(m_beta2, m_timestep))) /
                (1.0 - std::pow(m_beta1, m_timestep));

            // Update weights and biases
            m_weights[i] -= lr_t * m_m_w[i] / (m_v_w[i].sqrt() + m_epsilon);
            m_biases[i] -= lr_t * m_m_b[i] / (m_v_b[i].sqrt() + m_epsilon);
        }
    }
}



void Simple_MLP::train(Matrix& x, Matrix& y, double lr, int epoch, int batch_size, bool debug, int print_every)
{
    // To handle batches
    int total_batch = (x.cols_ % batch_size == 0) ? x.cols_ / batch_size : x.cols_ / batch_size + 1;
    Matrix curr_batch_x;
    Matrix curr_batch_y;
    int curr_start = 0;
    int curr_end = 0;

    // To handle average loss
    double sum = 0;
    vector<double> losses_batch(total_batch);

    for (int e = 0; e < epoch; ++e)
    {
        curr_start = 0;
        curr_end = 0;
        sum = 0;
        for (int b = 0; b < total_batch; ++b)
        {
            curr_start = b * batch_size;
            curr_end = b != total_batch - 1 ? curr_start + batch_size : x.cols_;
            curr_batch_x = x(0, x.rows_ - 1, curr_start, curr_end - 1);
            curr_batch_y = y(0, y.rows_ - 1, curr_start, curr_end - 1);

            forward(curr_batch_x);
            backprop(curr_batch_y);
            update(lr);

            losses_batch[b] = m_loss_func->mean_loss(m_cache_A[m_layer_sizes.size() - 1], curr_batch_y);
        }

        for (double& v : losses_batch)
            sum += v;
        m_losses.push_back(sum / total_batch);

        if (debug && (e+1) % print_every == 0)
        {
            std::cout << "epoch " << e + 1 << "     loss: " << m_losses[e] << "\n";
        }
    }
    if (debug)
    {
        std::cout << "epoch last " << "\tloss: " << m_losses[epoch - 1] << "\n";
    }
}

Matrix Simple_MLP::predict(Matrix &x)
{
    forward(x);
    return m_cache_A[m_layer_sizes.size() - 1];
}

void Simple_MLP::evaluate(Matrix &x, Matrix &y, Dataset& ds, int num_show)
{
    Matrix result = predict(x);
    double loss = m_loss_func->mean_loss(result, y);
    cout << "Evaluation Loss : " << loss << endl;

    Matrix temp;
    cout << "\n Predicted: ";
    Matrix denormed_result = ds.denormalizeY_STD(result(0, result.rows_ - 1, 0, num_show - 1));
    denormed_result.print();

    cout << "\n Actual   :";
    Matrix denormed_actual = ds.denormalizeY_STD(y(0, y.rows_ - 1, 0, num_show - 1));
    denormed_actual.print();
    cout << endl;
}

// Save the MLP weights and biases
void Simple_MLP::save(const std::string& filename)
{
    std::ofstream out(filename);
    if (!out)
    {
        std::cerr << "Error: Cannot open file for saving: " << filename << "\n";
        return;
    }

    //  Save layer sizes 
    out << m_layer_sizes.size() << "\n";
    for (int s : m_layer_sizes)
        out << s << " ";
    out << "\n";

    // Save weights
    out << m_weights.size() << "\n";
    for (auto& W : m_weights)
    {
        out << W.rows_ << " " << W.cols_ << "\n";
        for (int i = 0; i < W.rows_; ++i)
        {
            for (int j = 0; j < W.cols_; ++j)
                out << W(i, j) << " ";
            out << "\n";
        }
    }

    // Save biases
    out << m_biases.size() << "\n";
    for (auto& b : m_biases)
    {
        out << b.rows_ << " " << b.cols_ << "\n";
        for (int i = 0; i < b.rows_; ++i)
        {
            for (int j = 0; j < b.cols_; ++j)
                out << b(i, j) << " ";
            out << "\n";
        }
    }

    out.close();
    std::cout << "Model saved to " << filename << "\n";
}


// Load the MLP weights and biases
void Simple_MLP::load(const std::string& filename)
{
    std::ifstream in(filename);
    if (!in)
    {
        std::cerr << "Error: Cannot open file for loading: " << filename << "\n";
        return;
    }

    // Load layer sizes
    int num_layers;
    in >> num_layers;
    m_layer_sizes.resize(num_layers);
    for (int i = 0; i < num_layers; ++i)
        in >> m_layer_sizes[i];

    // Load weights
    int num_weights;
    in >> num_weights;
    m_weights.clear();
    for (int n = 0; n < num_weights; ++n)
    {
        int r, c;
        in >> r >> c;
        Matrix W(r, c);
        for (int i = 0; i < r; ++i)
            for (int j = 0; j < c; ++j)
                in >> W(i, j);
        m_weights.push_back(W);
    }

    // Load biases
    int num_biases;
    in >> num_biases;
    m_biases.clear();
    for (int n = 0; n < num_biases; ++n)
    {
        int r, c;
        in >> r >> c;
        Matrix b(r, c);
        for (int i = 0; i < r; ++i)
            for (int j = 0; j < c; ++j)
                in >> b(i, j);
        m_biases.push_back(b);
    }

    in.close();
    std::cout << "Model loaded from " << filename << "\n";
}

void Simple_MLP::init_optimizer_states()
{
    // Clear all states first
    m_vel_w.clear();  m_vel_b.clear();
    m_m_w.clear();    m_m_b.clear();
    m_v_w.clear();    m_v_b.clear();

    // Initialize only the required optimizer states
    if (m_optimizer_type == NONE)
        return;
    if (m_optimizer_type == SGD_MOMENTUM)
    {
        for (int i = 0; i < m_weights.size(); ++i)
        {
            m_vel_w.emplace_back(m_weights[i].rows_, m_weights[i].cols_, 0.0);
            m_vel_b.emplace_back(m_biases[i].rows_, m_biases[i].cols_, 0.0);
        }
    }
    else if (m_optimizer_type == ADAM)
    {
        for (int i = 0; i < m_weights.size(); ++i)
        {
            m_m_w.emplace_back(m_weights[i].rows_, m_weights[i].cols_, 0.0);
            m_m_b.emplace_back(m_biases[i].rows_, m_biases[i].cols_, 0.0);
            m_v_w.emplace_back(m_weights[i].rows_, m_weights[i].cols_, 0.0);
            m_v_b.emplace_back(m_biases[i].rows_, m_biases[i].cols_, 0.0);
        }
    }
}

void Simple_MLP::set_optimizer(Optimizer opt, double momentum, double beta1, double beta2, double eps)
{
    m_optimizer_type = opt;
    m_momentum = momentum;
    m_beta1 = beta1;
    m_beta2 = beta2;
    m_epsilon = eps;
    m_timestep = 0.0;

    init_optimizer_states(); // clean setup
}
