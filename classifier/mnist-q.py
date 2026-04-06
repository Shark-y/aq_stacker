"""
A simple neural network can be built from scratch in Python to classify the Iris dataset without using PyTorch. This involves defining the network architecture, activation functions, forward and backward propagation, and an update rule for weights and biases.
"""
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder, MinMaxScaler

import sys
sys.path.insert(0, "../lib") 
sys.path.insert(1, "../hdot") 
import neural_tools as ntools
import mnist 

# Suppress the Warning: ComplexWarning: Casting complex values to real discards the imaginary part
import warnings
import htest
import time
from neuralq import QNeuralNetwork, batch

# Alternatively, ignore all warnings
warnings.filterwarnings('ignore')

# 1. Data Preparation:

# Load the Iris dataset
new_size    = 28

# Load data & resize
train_dataset, test_dataset = mnist.load_datasets(new_size, normalize=True)
x_train, y_train            = mnist.get_dataset_xy(train_dataset)
x_test, y_test              = mnist.get_dataset_xy(test_dataset)

print (f'Shape Train X:{x_train.shape} Y:{y_train.shape} Test X:{x_test.shape} Y:{y_test.shape}')


# One-hot encode the target variable
encoder  = OneHotEncoder(sparse_output=False)
y_train  = encoder.fit_transform(y_train.reshape(-1, 1))

"""
print (x_train[0])
print (y_train[0])
print (x_test[0])
print (y_test[0])
"""
        
# 4. Training and Evaluation: Initialize and train the network

input_size  = x_train.shape[1]
hidden_size = 128  # Example hidden layer size
output_size = y_train.shape[1]
epochs      = 10
batch_size  = 1 # 64  # Desired batch size
learning_rate = 0.01 

"""
# Batch train/test data 
"""
x_train_batches = batch(x_train, batch_size)
y_train_batches = batch(y_train, batch_size)
x_test_batches = batch(x_test, batch_size)
y_test_batches = batch(y_test, batch_size)

# set global simulation options
device  = 'CPU' #'GPU'
simtype = 'sv-evolve' #'aer' 
htest.set_global_sim_options (device=device, simtype=simtype)

print (f'NN I={input_size} O={output_size} H={hidden_size} epochs={epochs} batch size: {batch_size} LR:{learning_rate}')
print (f'NN Train Batch Shape {x_train_batches[0].shape} len: {len(x_train_batches)}')
print (f'NN Test Batch Shape {x_test_batches[0].shape} len: {len(x_test_batches)}')
print (f'NN Device: {device} Sim Type:{simtype}')

nn = QNeuralNetwork(input_size, hidden_size, output_size, learning_rate=learning_rate, print_thresh=10000)

start_time = time.time()
nn.train_in_batches(x_train_batches, y_train_batches, epochs=epochs)
e1 = time.time() - start_time 

print(f"Train time: {e1:.3f}s Total Circuits: {nn.get_total_circuits()}")

# Evaluate on the test set
start_time = time.time()
predictions = nn.predict_in_batches(x_test_batches)
e1 = time.time() - start_time 

# This converts to list of indices
#true_labels = np.argmax(y_test, axis=1)
true_labels = y_test


accuracy    = np.mean(predictions == true_labels)
print(f"Eval on Test. Accuracy: {accuracy:.3f} time:{e1:.3f}s")        


