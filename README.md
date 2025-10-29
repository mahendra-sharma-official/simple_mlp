# Simple_MLP

# Required External Dependencies
	None

# Setup 
	1. If using visual studio then simply then everything required is in the repo itself so just run the .sln file present 
	2. If using other ide then all files are available and "Utils" folder is necessary 

# Few things to know about the current model
	1. It has almost all of the things needed created from the standard libraries
	2. It is beginner friendly as most of the code is self explainatory and comments are there where necessary
	3. It is made for learning purposes and documenting the project 

# Features 
	1. Few already avaiable activation and loss functions (in ml_functions.hpp)
	2. Dataset class that handles basic data setup (only loading from csv, splitting data, normalizing and denormalizing the data for now)
	3. Can save and load the model into a txt file (only saves/loads layer sizes, weights, biase)
	4. Has evaluate function to see how it performs on test data along with showing first n data with predictions and actual values (you choose this n)
	5. Has functionality to use optimizers (only sgd momentum and adam are implemented), easy to implement custom optimizers as they are abstracted

# Extra
	1. Obviously free to use this code anywhere you like as this is just a simple code which any ai models nowadays can write.
