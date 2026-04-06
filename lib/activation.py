import numpy as np

def sigmoid(x):
    """Applies the sigmoid function to a real/complex number or array."""
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(z):
    s = sigmoid(z)
    return s * (1 - s)

def tanh(x):
    """NumPy provides a highly optimized tanh() function for array operations."""
    return np.tanh (x)

# 2. Define activation functions
def relu(x):
    return np.maximum(0, x)

def leaky_relu(x, alpha=0.01):
    return np.maximum(x, alpha * x) # or np.where(x > 0, x, alpha * x)

# axis=1 matrix, axis=0 vector
def softmax(x, axis=1):
    exp_x = np.exp(x - np.max(x, axis=axis, keepdims=True)) # for numerical stability
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)

def born_rule(x, axis=-1):
    """
    Born Rule activation: P_i = |x_i|^2 / sum(|x_j|^2)
    Acts as a gentler alternative to Softmax.
    Row Sum: np.sum(a, axis=1) calculates the sum across rows.
    Column Sum: np.sum(a, axis=0) calculates the sum down columns.
    axis: axis=-1, the function calculates the Born Rule across columns (the classes) for each row (the sample) independently.
    """
    # 1. Square the values (magnitudes)
    # Using np.abs covers potential complex numbers in QML
    magnitudes_sq = np.abs(x)**2
    
    # 2. Sum for normalization (with epsilon to avoid div by zero)
    total_sq = np.sum(magnitudes_sq, axis=axis, keepdims=True) + 1e-12
    
    # 3. Return probability distribution
    return magnitudes_sq / total_sq

def mean_dev (data):
    return np.mean(data), np.std(data)