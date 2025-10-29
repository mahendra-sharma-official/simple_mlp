#include <iostream>
#include "simple_mlp.hpp"
#include "Utils/dataset.hpp"	

using namespace std;

int main()
{
	// Dataset load and cleanup
	// filetype : csv, assumes data is in each row per sample (f1,f2,...fn, t1,t2,..tn) [f = features, t = targets]
	// Loads the dataset in n_features * n_samples  shape (since it is prefered)
	Dataset ds("Training_Files/multiply.csv", 2, 1);
	ds.m_X = ds.normalizeX_STD();
	ds.m_Y = ds.normalizeY_STD();
	vector<Dataset> splited_ds = ds.split(0.6);

	// Core neural network initialization
	vector<int> layer_sizes = { 2, 10, 6, 4, 1 };
	vector<Activation_Function* > activations_func = { new LeakyReLU() ,new Linear() };
	Loss_Function* loss_func = new MSELoss();
	Simple_MLP model(layer_sizes, activations_func, loss_func);

	//Optimizers if any
	model.set_optimizer(NONE,0.9);

	// Hyperparameters
	double lr = 0.01;
	int epochs = 100;
	int batch_size = 100;

	// Debugging and monitoring
	int print_every = epochs / 10;
	bool use_debug = true;

	// Loading model if needed, (note: only loads layer_sizes, weights and biases	
	// Model initialized should have same layer_sizes as the data
	string load_file_path = "saved_models/model.txt";
	char should_load = 'n';
	cout << "Load model? : ";
	cin >> should_load; 
	if (should_load == 'y' || should_load == 'Y')
		model.load(load_file_path);
	cout << endl;
	
	// Training model
	model.train(splited_ds[0].m_X, splited_ds[0].m_Y, lr, epochs, batch_size, use_debug, print_every);

	// Evaluate model
	model.evaluate(splited_ds[1].m_X, splited_ds[1].m_Y, ds, 10);

	// Saving the model
	string save_file_path = "saved_models/model.txt";
	char should_save = 'n';
	cout << "Save model? : ";
	cin >> should_save;
	if (should_save == 'y' || should_save == 'Y')
		model.save(save_file_path);
	cout << endl;

	return 0;
}
