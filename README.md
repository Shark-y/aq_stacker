# AQ-Stacker: An Adaptive Quantum Matrix Multiplication Algorithm with Scaling via Parallel Hadamard Stacking

Matrix multiplication (MatMul) is the computational backbone of
modern machine learning, yet its classical complexity remains a bottleneck for large-scale data processing. We propose a hybrid quantum classical algorithm for matrix multiplication based on an adaptive configuration of Hadamard tests. By leveraging Quantum Random Access
Memory (QRAM) for state preparation, we demonstrate that the complexity of computing the inner product of two vectors can be reduced to
O(log N). We introduce an "Adaptive Stacking" framework that allows
the algorithm to dynamically reconfigure its execution pattern—from
sequential horizontal stacking to massive vertical parallelism—based
on available qubit resources. This flexibility enables a tunable time complexity range, theoretically reaching O(N^2) on fault-tolerant systems while maintaining compatibility with near-term hardware. We
validate the numerical stability of our approach through a Quantum
Machine Learning (QML) simulation, achieving 96% accuracy on the
MNIST handwritten digit dataset. Our results suggest that adaptive
quantum MatMul provides a viable path toward super-classical efficiency in high-dimensional linear algebra operations

More details in doc/paper.pdf

## Folder Layout

* classifier: IRIS, MNIST classifiers using our algorithm (See experimental results in paper).
* htest: Algorithm implementation using the Hadamard Test.
* lib : Utility code.
* sampling_overhead: Experiment to the effect of Shanon Entropy as a "noise supressor".

## Precision and Sampling Overhead of the Hadamard Test

![](sampling_overhead/entropy_normal_uniform_1024.png "Title")
![](sampling_overhead/entropy_normal_uniform_65536.png "Optional Title")

Figure 1: Persistence of the Entropy Dividend across Sampling
Scales. In both the low-shot (a) and high-shot (b) regimes, the Expected
Variance (shot noise) for Normal States (red) shows no statistically significant correlation with entropy (p = 0.218). Conversely, Uniform States
(green) exhibit a powerful and statistically significant negative correlation
(r = −0.9365, p < 0.0001), demonstrating that high-entropy quantum states
inherently suppress measurement noise in the AQ-Stacker framework.