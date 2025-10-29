#pragma once
#include "Utils/matrix.hpp"	
#include "Utils/ml_functions.hpp"
#include "Utils/dataset.hpp"
#include "Utils/frand.hpp"
#include <vector>
#include <string>  

using namespace std;

class Simple_MLP
{
public:

    vector<int> m_layer_sizes;
    vector<Matrix> m_weights;
    vector<Matrix> m_biases;
    vector<Matrix> m_cache_A;
    vector<Matrix> m_cache_Z;
    vector<Matrix> m_grad_w;
    vector<Matrix> m_grad_b;
    vector<double> m_losses;
    vector<Activation_Function* > m_activations;
    Loss_Function* m_loss_func;

    Simple_MLP(vector<int>&, vector<Activation_Function*>&, Loss_Function*&);

    // functions
    void forward(Matrix& x);
    void backprop(Matrix& y);
    void update(double lr);
    void train(Matrix& x, Matrix& y, double lr, int epoch, int batch_size, bool debug = false, int print_every = 1);

    Matrix predict(Matrix& x);
    void evaluate(Matrix& x, Matrix& y, Dataset& ds, int num_show);
    void save(const std::string& filename);
    void load(const std::string& filename);

    //Optimizer related
    // Optimizer configuration
    Optimizer m_optimizer_type = NONE;
    double m_momentum = 0.0;
    double m_beta1 = 0.9;
    double m_beta2 = 0.999;
    double m_epsilon = 1e-8;
    double m_timestep = 0.0;

    // State containers (only used if optimizer is active)
    std::vector<Matrix> m_vel_w, m_vel_b;   // For SGD momentum
    std::vector<Matrix> m_m_w, m_m_b;       // For Adam
    std::vector<Matrix> m_v_w, m_v_b;

    // Internal setup helper
    void init_optimizer_states();
    void set_optimizer(Optimizer opt, double momentum = 0.0,
        double beta1 = 0.9, double beta2 = 0.999, double eps = 1e-8);
};
