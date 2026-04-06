import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm, binned_statistic, pearsonr
import sys
sys.path.insert(0, '../../../../E03-Hybrid/DPE-HT/hdot') 
import htest
import htest_executor as executor

def get_shannon_entropy(vector):
    p = np.square(np.abs(vector))
    p = p[p > 1e-12]
    return -np.sum(p * np.log2(p))

# Stavevector probabilistic sampling
def hadamard_test(vec_a, vec_b, shots) : 
    qc      = htest.inner_1D (vec_a, vec_b, sim=False)
    probs   = executor.simulate_svs([qc], shots)[0]
    inner_product = (probs[0] - probs[1]) 
    return inner_product

# Setup
N       = 32
shots   = 1024 # 8192  65536   32768 16384 
trials  = 500

#htest.set_global_sim_options (shots=shots) 

# Compare trials DIFFERENT random pairs for Low vs High Entropy
n_entropies = []
n_variances = []

u_entropies = []
u_variances = []

print (f'N: {N} Shots: {shots} Trials: {trials}')

for _ in range(trials):
    # ------ Normal
    # Generate a vector with a random "sparsity" (changing entropy)
    n_vec_a = np.random.normal(0, 1, N) # normal
    
    # Masking some elements to create low entropy versions
    p = [np.random.rand(), 1-np.random.rand()]
    
    # Normalize with float64 to ensure sum is exactly 1
    p = p / np.sum(p, dtype=np.float64)
    
    # Randomly zero out some elements to create different entropy levels
    mask = np.random.choice([0, 1], size=N, p=p)
    if np.sum(mask) == 0: mask[0] = 1 # Avoid zero vector
    
    n_vec_a *= mask
    n_vec_a /= np.linalg.norm(n_vec_a)

    n_vec_b = np.random.normal(0, 1, N) # normal
    n_vec_b /= np.linalg.norm(n_vec_b)

    #z1 = np.dot(n_vec_a, n_vec_b)
    z = hadamard_test(n_vec_a, n_vec_b, shots)
    #print (f'z={z:.5f} z1={z1:.5f}') # {vec_a} {vec_b}')
    
    # The variance we expect to see
    theoretical_var = (1 - z**2) / shots
    
    n_entropies.append(get_shannon_entropy(n_vec_a)) #h)
    n_variances.append(theoretical_var)

    # ------ Uniform
    u_vec_a = np.random.uniform(0, 1, N) 
    u_vec_a *= mask
    u_vec_a /= np.linalg.norm(u_vec_a)

    u_vec_b = np.random.uniform(0, 1, N) 
    u_vec_b /= np.linalg.norm(u_vec_b)
    #z1 = np.dot(u_vec_a, u_vec_b)
    z1 = hadamard_test(u_vec_a, u_vec_b, shots)
    
    u_entropies.append(get_shannon_entropy(u_vec_a)) 
    u_variances.append((1 - z1**2) / shots)

# Find the crossing point
idx     = np.argwhere(np.diff(np.sign(np.array(u_variances) - np.array(n_variances)))).flatten()
cross_h = u_entropies[idx[0]] if len(idx) > 0 else None

# 2. Binning the data
bin_means, bin_edges, binnumber = binned_statistic(n_entropies, n_variances, statistic='mean', bins=15)
bin_width = (bin_edges[1] - bin_edges[0])
bin_centers = bin_edges[1:] - bin_width/2

# ---- Uniform
bin_means1, bin_edges1, binnumber1 = binned_statistic(u_entropies, u_variances, statistic='mean', bins=15)
bin_width1 = (bin_edges1[1] - bin_edges1[0])
bin_centers1 = bin_edges1[1:] - bin_width1/2

# 3. Plotting the Trend
plt.figure(figsize=(10, 6))
plt.scatter(n_entropies, n_variances, alpha=0.15, color='gray', label='Normal States')
plt.plot(bin_centers, bin_means, 'o-', color='red', linewidth=3, label='Mean Normal Variance (The "Tax" Curve)')

# -- Uniform
plt.scatter(u_entropies, u_variances, alpha=0.15, color='cyan', label='Uniform States')
plt.plot(bin_centers1, bin_means1, 'o-', color='green', linewidth=3, label='Mean Uniform Variance (The "Dividend" Curve)')

# crossing point
if cross_h:
    plt.axvline(cross_h, color='#9467bd', linestyle='--', label=f'Crossing Point (H≈{cross_h:.2f})')

plt.axhline(1/shots, color='black', linestyle='--', label='Max Theoretical Noise')
plt.xlabel("Shannon Entropy (H)")
plt.ylabel("Expected Variance (Shot Noise)")

plt.title(f"The 'Entropy Tax/Dividend': How Randomness Affects Hadamard Noise. Shots:{shots} D:{N}")
plt.legend()
plt.grid(True, alpha=0.3)
fname = f"entropy6_cross_{shots}.png"
plt.savefig(fname)

print (f'Saved {fname}')

"""
# Calculate the Pearson Correlation Coefficient (r) between the Shannon Entropy and the Mean Variance.
"""
def pearson_correlation (label, bin_centers, bin_means):
    r_value, p_value = pearsonr(bin_centers, bin_means)

    print(f"{label} Pearson Correlation Coefficient (r): {r_value:.4f}")
    print(f"{label} P-value: {p_value:.4f}")

    # Interpretation: A p-value < 0.05 often indicates a statistically significant correlation
    if p_value < 0.05:
        print("The correlation is statistically significant.")
    else:
        print("The correlation is not statistically significant.")

"""
Results
Normal Pearson Correlation Coefficient (r): -0.3379
Normal P-value: 0.2180
The correlation is not statistically significant.
Uniform Pearson Correlation Coefficient (r): -0.9365
Uniform P-value: 0.0000
The correlation is statistically significant.
"""
pearson_correlation ('Normal', bin_centers, bin_means)
pearson_correlation ('Uniform', bin_centers1, bin_means1)
