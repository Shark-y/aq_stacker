import numpy as np
import htest, htest_executor as executor
import time
from qiskit.circuit import Parameter
from qiskit.circuit.library import StatePreparation
from qiskit import QuantumRegister, ClassicalRegister, QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit import transpile
import random
import htest_stacker as stacker

"""
# Tests
"""   
def dump_mat (lbl,M):
    print (lbl)
    print (M)


def random_mat (rows=4, cols=10):
    return np.random.randn(rows, cols)

# Matrix product test
def _test_matn_dot ():
    m, n    = 4,4
    o, p    = 4,4
    
    #htest.set_global_sim_options(optimization_level='stack')
    print (f'\n==> Test matrix QDOT A={m}x{n} B={o}x{p}')
    
    A       = np.random.randn(m, n) #rows, cols)
    B       = np.random.randn(o, p) #cols, rows)
    start_time = time.perf_counter()
    C       = np.dot (A,B)
    e1      = time.perf_counter() - start_time
   
    start_time = time.time()
    C1 = htest.dot(A,B, debug=True)
    end_time = time.time()
    
    print (f'Shape A:{A.shape} B:{B.shape} C:{C.shape} Cq:{C1.shape} QTime:{end_time - start_time:.2f}s CTime:{e1:.6f}s')
    #print (A) 
    #print (B) 
    dump_mat ('C=AB classic', C) 
    dump_mat ('C=AB Hadamard', C1)
    
    # Flatten matrices for correlation calculation
    correlation = np.corrcoef(C.flatten(), C1.flatten())[0, 1]
    print(f"Correlation between C and C1: {correlation}")
    
    # Euclidean Distance. Smaller distances imply greater similarity.
    euclidean_distance = np.linalg.norm(C - C1)
    print(f"Euclidean distance between Matrix1 and Matrix2: {euclidean_distance}")

    # Frobenius Norm (same as Euclidean distance for matrices)
    frobenius_norm = np.linalg.norm(C - C1, 'fro')
    print(f"Frobenius norm between Matrix1 and Matrix2: {frobenius_norm}")
 
   
#def _test_dotn(ideal=False, shots=16384): 
def _test_dotn(shots=16384): 
    ideal = shots == 0
    htest.set_global_sim_options(shots = shots)
    
    dim = random.randint(6, 20) #5
    print (f'\n===> Test v1 dot v2 Dim={dim} Ideal:{ideal} Shots: {shots}') 

    v1  = np.random.randn(dim)
    n1  = np.linalg.norm(v1)
    a1  = v1 / n1
    v2  = np.random.randn(dim)
    n2  = np.linalg.norm(v2)
    a2  = v2 / n2
    
    #z = htest.dot (a1, a2, sim=False, debug=True) 
    #print (z)
    
    t0 = time.time()
    z = htest.dot (a1, a2, sim=False, debug=True) # not ideal
    #if ideal:
    # [{0: np.float64(0.31752970881426573), 1: np.float64(0.6824702911857339)}]
    probs = executor.simulate_svs([z], shots=shots)[0]
    z = (probs[0] - probs[1]) * (n1 * n2)
    #z *= (n1 * n2)
    #z = htest.dot (a1, a2, sim=not ideal, debug=True) * n1 * n2
    e0 = time.time() - t0
    
    t0 = time.perf_counter_ns()
    classic_z = np.dot(v1, v2)
    e1 = (time.perf_counter_ns() - t0) * 10e-9
    
    # Verify    
    print (f'v1={v1}')
    print (f'v2={v2}')
    print (f'HT-Dot    = {z} time:{e0:.6f}') 
    print (f'Dot(v1,v2)= {classic_z} time:{e1:.6f}')



def _test_matrix_sum (shots=16384):
    ideal = shots == 0
    print (f'\n==> Test Matrix SUM Shots:{shots} Ideal: {ideal}')
    A = random_mat(3, 2)
    B = random_mat(1, 2)
    #print (A)
    #print (B)
    htest.set_global_sim_options(shots=shots)
    
    C = htest.add (A, B, debug=True)
    print ('Classic C = A + B')
    print (C)
    print ('Quantum = A + B')
    print (np.add(A,B))
    
# Test: sum 2 numbers (a,b)
def _test_sum_a_b (shots=65536, sim=True) :
    a = np.random.randn()
    b = np.random.randn()
    
    print (f'\n==> Test 2 number sum ({a}, {b}) Shots={shots}')
    htest.set_global_sim_options (shots=shots)
    r = htest.add(a, b, sim=sim)
    if sim :
        print (f'Quantum ({a}, {b}) = {r}')
        print (f'Classic  {a} + {b} = {a+b}')
    else :
        print (r)
        print (r['qc'])

# Modified hadamard test. 7x Slower. Modified: 0.780651s, standard:  0.110351s
def dot_1D_modified (v1, v2, eval_cplex_part=False, measure=True, sim=False):
    nqubits  = int(np.log2(len(v1)))
    circ_psi = htest.prepare_state(nqubits, v1)
    circ_phi = htest.prepare_state(nqubits, v2)

    # Psi
    psi_controlled = circ_psi.control (1, '1')
    
    # Phi-dagger
    phi_controlled = circ_phi.inverse().control (1, '0')

    anc = QuantumRegister(1, 'ancilla')
    q   = QuantumRegister(nqubits, 'qubit')
    
    if measure :
        h_test = QuantumCircuit(anc, q, ClassicalRegister(1))
    else :
        h_test = QuantumCircuit(anc, q)
        
    #definition  = [anc[0]] + [q[index] for index in range(nqubits)]
    U_range = [i for i in range(1 + nqubits)]
    
    h_test.h(anc[0])
    
    if eval_cplex_part:
        h_test.sdg(anc[0])

    h_test.append(psi_controlled, U_range)
    h_test.append(phi_controlled, U_range)
    
    h_test.h(anc[0])
    
    if measure :
        h_test.measure(0, 0)
    
    # visualize it
    #target_basis = ['rx', 'ry', 'rz', 'cx']
    #t1 = transpile(h_test, basis_gates=target_basis, optimization_level=3)
    print (h_test)
    #print (t1.size())
    
    if sim :
        # measure the ancilla
        counts, shots = executor.simulate(h_test, 16384)
        Z = 2 * counts['0']/shots - 1
        return Z
    else :
        return h_test
 
# Test for the modified Hadamard test circuit 
def test_htest_modified(shots = 0):
    #htest.set_global_sim_options(shots = shots)
    print (f'\n==> Test the modified HT circuit shots:{shots}')
    dim = 4
    v1  = np.random.randn(dim)
    n1  = np.linalg.norm(v1)
    a1  = v1 / n1
    v2  = np.random.randn(dim)
    n2  = np.linalg.norm(v2)
    a2  = v2 / n2
    t0 = time.time()
    z1 = dot_1D_modified (a1, a2, sim=True)
    e0 = time.time() - t0
    
    t0 = time.time()
    z2 = htest.inner_1D (a1, a2, sim=True)
    e1 = time.time() - t0
    
    #z = htest.dot_1D_q (a1, a2, sim=True)
    p = np.dot (v1, v2)
    print (f'HTM = {z1 * n1 * n2:.10f} t: {e0:4f}s')
    print (f'HT  = {z2 * n1 * n2:.10f} t: {e1:4f}s')
    print (f'DP  = {p}')

def _test_stacker ():
    m, n    = 4,4
    o, p    = 4,4
    
    
    A       = np.random.randn(m, n) #rows, cols)
    B       = np.random.randn(o, p) #cols, rows)
    mode    = 'n_squared_balanced' #'single-column' #'single-row' 'buffer'
    shots   = 16384
    htest.set_global_sim_options (shots=shots, optimization_level=mode)
    print (f'\n==> Test circuit stacking QDOT A={m}x{n} B={o}x{p} Mode:{mode} Shots:{shots}')

    C = htest.dot_2D (A, B)
    
    dump_mat ('C-HT', C)
    dump_mat ('C-Numpy', A @ B)
    
    
if __name__ == '__main__':
    
    #htest.set_global_sim_options(simtype = 'sampler', backend='least_busy')
    #htest.set_global_sim_options(simtype = 'sampler', backend='ibm_boston')
    #htest.set_global_sim_options(simtype = 'sampler')
    
    _test_matn_dot ()
    _test_dotn(shots=0) # ideal
    _test_dotn(shots=131072)
    
    _test_stacker()
    
    
    _test_sum_a_b (sim=True)
    _test_matrix_sum (shots=16384) # Ideal: shots=0 
    
    