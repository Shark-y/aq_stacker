"""
A simple neural network can be built from scratch in Python to classify the Iris dataset without using PyTorch. This involves defining the network architecture, activation functions, forward and backward propagation, and an update rule for weights and biases.
"""
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, MinMaxScaler

import sys
sys.path.insert(0, "../lib") 
sys.path.insert(1, "../hdot") 
import neural_tools as ntools

# Suppress the Warning: ComplexWarning: Casting complex values to real discards the imaginary part
import warnings
import htest
import time
from neuralq import QNeuralNetwork, batch
#from neuralc import CNeuralNetwork

# Alternatively, ignore all warnings
warnings.filterwarnings('ignore')

# 1. Data Preparation:

# Load the Iris dataset
iris    = load_iris()
X       = iris.data
y       = iris.target.reshape(-1, 1)

# One-hot encode the target variable
encoder  = OneHotEncoder(sparse_output=False)
y_onehot = encoder.fit_transform(y)

# Split data into training and testing sets
x_train, x_test, y_train, y_test = train_test_split(X, y_onehot, test_size=0.2, random_state=42)

# Scale features
#scaler  = StandardScaler()
scaler  = MinMaxScaler()
x_train = scaler.fit_transform(x_train)
x_test  = scaler.transform(x_test)

        
# 4. Training and Evaluation: Initialize and train the network
"""
# reshape y_train/y_test to match x_train (120, 3) -> (120, 4)
y_train    = np.pad(y_train, ((0, 0), (0, 1)), mode='constant', constant_values=0)
y_test     = np.pad(y_test, ((0, 0), (0, 1)), mode='constant', constant_values=0)
"""

"""
# reshape x_test, y_test from (30,4) to (32,4) pad with zeros
x_test = ntools.pad_array(x_test, (32,4))
y_test = ntools.pad_array(y_test, (32,4))
"""

input_size  = x_train.shape[1]
hidden_size = 4  # Example hidden layer size
output_size = y_train.shape[1]
epochs      = 240 # c: 96.7% == q: 96.7%
batch_size  = 10  # Desired batch size
learning_rate = 0.01 

# Batch train/test data  
x_train_batches = batch(x_train, batch_size)
y_train_batches = batch(y_train, batch_size)
x_test_batches = batch(x_test, batch_size)
y_test_batches = batch(y_test, batch_size)

print (f'NN I={input_size} O={output_size} H={hidden_size} epochs={epochs} batch size: {batch_size} LR:{learning_rate}')
print (f'NN Train Batch Shape {x_train_batches[0].shape} len: {len(x_train_batches)}')
print (f'NN Test Batch Shape {x_test_batches[0].shape} len: {len(x_test_batches)}')


start_time = time.time()

# Note: Must train in batches else accuracy flops
nn = QNeuralNetwork(input_size, hidden_size, output_size, learning_rate=learning_rate, shots=32768, print_thresh=1000)
nn.train_in_batches(x_train_batches, y_train_batches, epochs=epochs)

e1 = time.time() - start_time 

print(f"Train time: {e1:.3f}s Total Circuits: {nn.get_total_circuits()}")

# Evaluate on the test set (always use batches)
start_time = time.time()

#predictions = nn.predict(x_test)
predictions = nn.predict_in_batches(x_test_batches)

e1 = time.time() - start_time 

true_labels = np.argmax(y_test, axis=1)

#print (predictions)
#print (true_labels.tolist())

accuracy    = np.mean(predictions == true_labels)
print(f"Eval on Test. Accuracy: {accuracy:.3f} time:{e1:.3f}s")        


