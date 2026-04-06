import htest
import time
import numpy as np
import activation 

"""
A hybric classical-quantum Neural Network using the Hadarmard test
see neural-perf.txt for results
"""
# https://www.google.com/search?q=split+a+numpy+array+of+shape+%28120%2C4%29+into+n+size+batches&client=firefox-b-1-e&sca_esv=fbce5c1644a5d5c8&channel=entpr&ei=HL8EaZPIEciP7NYP8PTSyQM&ved=0ahUKEwiTxvXoys6QAxXIB9sEHXC6NDkQ4dUDCBM&uact=5&oq=split+a+numpy+array+of+shape+%28120%2C4%29+into+n+size+batches&gs_lp=Egxnd3Mtd2l6LXNlcnAiOHNwbGl0IGEgbnVtcHkgYXJyYXkgb2Ygc2hhcGUgKDEyMCw0KSBpbnRvIG4gc2l6ZSBiYXRjaGVzMgUQABjvBTIIEAAYgAQYogQyCBAAGIAEGKIEMgUQABjvBTIFEAAY7wVI-FZQyQVY60ZwAXgBkAEAmAGqAqAB4BuqAQYwLjcuMTC4AQPIAQD4AQGYAgygAu0RwgIKEAAYsAMY1gQYR8ICCBAhGKABGMMEwgIKECEYoAEYwwQYCpgDAIgGAZAGCJIHBTEuMy44oAf4SLIHBTAuMy44uAfmEcIHBTAuNy41yAcj&sclient=gws-wiz-serp
def batch (arr, batch_size):
    return [arr[i:i + batch_size] for i in range(0, arr.shape[0], batch_size)]

def dump_batch (batches):
    # Example: Print shapes of the resulting batches
    for i, batch in enumerate(batches):
        print(f"Batch {i+1} shape: {batch.shape}")


# 3. Neural Network Class:
class QNeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size, learning_rate=0.01, shots=16384, print_thresh=1000):
        self.weights_input_hidden   = np.random.randn(input_size, hidden_size) * learning_rate
        self.bias_hidden            = np.zeros((1, hidden_size))
        self.weights_hidden_output  = np.random.randn(hidden_size, output_size) * learning_rate
        self.bias_output            = np.zeros((1, output_size))
        self.learning_rate          = learning_rate
        self.total_circuits         = 0
        self.print_thresh           = print_thresh
        
        # Note: shots come into play if the sim type != sv-evolve
        if shots > 16384:
            htest.set_global_sim_options (shots=shots)
    
    def linear_qdot_simplified (self, X, W, B):
        self.total_circuits += (X.shape[0] * W.shape[1])
        return htest.dot(X,W) + B

    def linear_qdot_full (self, X, W, B):
        self.total_circuits += (X.shape[0] * W.shape[1]) + (X.shape[0] * X.shape[1])
        return htest.add (htest.dot(X,W), B)
        
    def forward_qdot(self, X):
        #print (f'Shape X: {X.shape} W1:{self.weights_input_hidden.shape} B1:{self.bias_hidden.shape}')
        #self.z1 = htest.dot(X, self.weights_input_hidden) + self.bias_hidden        
        self.z1 = self.linear_qdot_simplified(X, self.weights_input_hidden, self.bias_hidden)

        self.a1 = activation.sigmoid(self.z1) # tanh relu sigmoid

        #print (f'a1: {self.a1} Who:{self.weights_hidden_output}')
        #self.z2 = htest.dot(self.a1, self.weights_hidden_output) +  self.bias_output
        self.z2 = self.linear_qdot_simplified(self.a1, self.weights_hidden_output, self.bias_output)
        
        self.a2 = activation.softmax(self.z2)
        return self.a2
   

    def forward(self, X):
        return self.forward_qdot(X)
        
    def backward(self, X, y, output):
        # Output layer error. Purely classical
        delta2  = output - y
        #dW2    = htest.dot(self.a1.T, delta2)
        dW2     = np.dot(self.a1.T, delta2)
        db2     = np.sum(delta2, axis=0, keepdims=True)
        
        # Hidden layer error
        #delta1 = htest.dot(delta2, self.weights_hidden_output.T) * sigmoid_derivative(self.z1)
        #dW1    = htest.dot(X.T, delta1)
        delta1  = np.dot(delta2, self.weights_hidden_output.T) * activation.sigmoid_derivative(self.z1)
        dW1     = np.dot(X.T, delta1)
        db1     = np.sum(delta1, axis=0, keepdims=True)

        # Update weights and biases
        self.weights_hidden_output -= self.learning_rate * dW2
        self.bias_output -= self.learning_rate * db2
        self.weights_input_hidden -= self.learning_rate * dW1
        self.bias_hidden -= self.learning_rate * db1

    def train(self, X, y, epochs=1000):
        for epoch in range(epochs):
            start_time  = time.time()
            # 1.7s
            output      = self.forward(X)
            self.backward(X, y, output)
            
            end_time    = time.time()
            #print(f'F/B Epoch: {epoch}/{epochs} Time:{end_time - start_time:.2f}s')
            """
            if epoch % 50 == 0:
                loss = -np.sum(y * np.log(output + 1e-9)) / len(y) # Cross-entropy loss
                print(f"Epoch {epoch}/{epochs}, Loss: {loss:.4f} Time:{end_time - start_time:.2f}s")
            """
            
    def train_in_batches(self, X, y, epochs=1000):
        t           = len(X)
        start_time  = time.time()
        
        for i, (x, Y) in enumerate(zip(X, y)):
            self.train (x, Y, epochs)
            
            if i % self.print_thresh == 0 : # 5000
                end_time = time.time() # 7m
                print(f'Trained Batch: {i}/{t} for {epochs} epochs. Time:{end_time - start_time:.3f}s')
                start_time = time.time()
            
    def predict(self, X):
        output = self.forward(X)
        # This returns the label. argmax = index of highes val across rows
        return np.argmax(output, axis=1)
        
    def predict_in_batches(self, batches):
        labels = []
        for batch in batches:
            output = self.predict(batch)
            labels.extend(output.tolist())
        return labels

    def get_total_circuits(self):
        return self.total_circuits