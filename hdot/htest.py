# https://medium.com/colibritd-quantum/tips-to-ace-your-hadamard-test-87208a1a2b15
#import qiskit
from qiskit import QuantumRegister, ClassicalRegister, QuantumCircuit
import qiskit.quantum_info as qi
import numpy as np
import time
import htest_executor as executor
import warnings
warnings.filterwarnings("ignore")

"""
Dot product estimation using inner product via Hadamard Test.
Notes:
    1) Works for real numbers (1D, 2D) or complex.
    2) Large number of HT-circuits for 2D products 1/dot product.
    3) Large simulation times due to the inneficiency of the simulator.
"""

# For simulation (private)
__dot_sim_shots = 16384
__dot_sim_dev   = 'CPU'
__dot_sim_type  = 'sv-evolve' # aer, sampler, hw
__dot_optim     = 'buffer' # 'stack'
__dot_backend   = None 
__dot_log_level = 0

def set_global_sim_options (shots=16384, device='CPU', simtype='sv-evolve', backend=None, optimization_level='buffer', log_level=0) :
    global __dot_sim_shots 
    global __dot_sim_dev   
    global __dot_sim_type  
    global __dot_backend
    global __dot_log_level
    global __dot_optim
    __dot_sim_shots = shots
    __dot_sim_dev   = device
    __dot_sim_type  = simtype
    __dot_optim     = optimization_level
    __dot_backend   = backend
    __dot_log_level = log_level
    return

# Time complexity O(N)   
def prepare_state (n , v):
    qc  = QuantumCircuit(n)

    # Must avoid reset if inversion is needed
    # initialize automatically applies a reset before preparing the state, making the circuit non-invertible.
    qc.prepare_state(v) 
    return qc
    
def sigma_z(_circuit):
    counts, shots = executor.simulate (_circuit, shots=__dot_sim_shots)
    return (counts['0'] - counts['1'])/shots

def dot (a, b, eval_cplex_part = False, sim=False, debug=False):
    """ Dot product for a 1-D or 2-D numpy arrays """
    if a.ndim != b.ndim :
        raise ValueError(f'Dimensions must match {a.shape} != {b.shape}')
        
    if a.ndim == 1 :
        return inner_1D (a, b, eval_cplex_part, True, sim)  
    else : 
        return dot_2D (a, b, eval_cplex_part, sim, debug=debug)
    
def inner_1D (v1, v2, eval_cplex_part = False, measure=True, sim=False):
    """ Inner product of 2 1D vectors (v1, v2) L2 normalized """
    # arrays must be power 2
    v1 = validate(v1)
    v2 = validate(v2)
    return inner_1D_block (v1, v2, eval_cplex_part, measure, sim)

# Total complexity: O(N) ->  O(N) prep-v1, O(N) prep-v2, O(N) controlled gate conversion, O(1) ancilla
# $$\text{Total Complexity} = O(N) \text{ (prep } v1) + O(N) \text{ (prep } v2) + O(N) \text{ (controlled gate conversion)} + O(1) \text{ (ancilla gates)}$$ $$\text{Total Complexity} = O(N)$$     
def inner_1D_block (v1, v2, eval_cplex_part = False, measure=True, sim=False):
    """
    Quantum Circuit (Hadamard Test) for the Inner product (v1, v2) usng log2(v-size) qubits 
    Set eval_cplex_part = True if you want the complex part (2nd run required)
    """
    nqubits  = int(np.log2(len(v1)))
    circ_psi = prepare_state(nqubits, v1)   # O(N)
    circ_phi = prepare_state(nqubits, v2)   # O(N)

    # Build the operator U (the composition of Uφ† Uψ shown in the circuit diagrams above):
    # Append it to the existing psi circuit, then extract it - O(N)
    U_phi_dagger    = circ_phi.to_instruction(label = "U_phi^dagger").inverse()

    U_circ          = circ_psi.copy()
    U_circ.compose(U_phi_dagger, inplace=True)  # O(N)

    # Then create a controlled gate out of it - O(N)
    U_controlled_gate = (U_circ.to_gate(label = "U")).control(1)

    # Constant O(1)
    anc = QuantumRegister(1, 'ancilla')
    q   = QuantumRegister(nqubits, 'qubit')
    
    if measure :
        h_test = QuantumCircuit(anc, q, ClassicalRegister(1))
    else :
        h_test = QuantumCircuit(anc, q)
        
    definition  = [anc[0]] + [q[index] for index in range(nqubits)]

    h_test.h(anc[0])
    
    if eval_cplex_part:
        h_test.sdg(anc[0])

    h_test.append(U_controlled_gate, definition)
    h_test.h(anc[0])
    
    if measure :
        h_test.measure(0, 0)
    
    # visualize it
    #print (h_test.decompose())
    
    if sim :
        # measure the ancilla
        avg_Z = sigma_z(h_test)
        return avg_Z
    else :
        return h_test

def dot_2D_prep (A, B, eval_cplex_part = False, measure=True, debug=False):
    """
    Dot Prod of 2-D arrays (A, B) circuit preparation
    """
    buffer  = []
    
    # Circuit generation (Prep) 
    # Dot2D for 16 circuits Prep: 0.2369 Sim: 0.0552s
    # SLOW: Prep ~ 0.23s for 16 Dot1D ~0.015s/Dot1D 
    start_time = time.time()
    for i in range (len(A)) :
        for j in range (B.shape[1]) :
            row = A[i]
            col = B[:,j]
            Nr  = np.linalg.norm(row)
            Nc  = np.linalg.norm(col)

            # If the entire row/col is zero, create a dummy Circ for sim
            if np.all(row == 0) or np.all(col == 0) :
                dummy = QuantumCircuit(1,1)
                buffer.append({'qc': dummy , 'Nf': 0.0})
            else :
                # Dot-1D 0,0 0.016s
                t1  = time.time()
                obj = {'qc': inner_1D(row/Nr, col/Nc, measure=measure), 'Nf': Nr * Nc}
                buffer.append(obj)
                el  = time.time() - t1
                
                if __dot_log_level > 2:
                    print (f'DBG: Dot-1D Prep/Measure={measure} {i},{j} {el:.3f}s')
                    
    e0 = time.time() - start_time 
    return buffer, e0
 
def buffer_sim (buffer):
    """
    Simulate a buffer of HT circuits
    """
    device    = __dot_sim_dev
    shots     = __dot_sim_shots
    backend   = __dot_backend
    
    return executor.buffer_sim (buffer, mode=__dot_sim_type, shots=shots, backend=backend, device=device)
  
def buffer_post_proc (buffer, all_counts):
    """
    Post process counts after buffer simulation: Calc Zi = (P[0]-P[1]) * Nf
    """
    C = np.empty(len(buffer))
    
    # Post processing
    for idx, obj in enumerate(buffer):
        counts  = all_counts[idx]
        Nf      = obj['Nf']
        
        # Some times keys don' exist :(
        c0      = counts[0] if 0 in counts else 0
        c1      = counts[1] if 1 in counts else 0
        z       = (c0 - c1) * Nf
        C[idx]  = z
    return C
    
def dot_2D (A, B, eval_cplex_part=False, sim=False, debug=False):    
    """
    Dot Prod of 2-D arrays (A, B) is equiv to multiplication 
    """
    if A.shape[1] != B.shape[0] :
        raise ValueError(f'Cols in A must equal rows in B')
        
    C       = np.empty(A.shape[0] * B.shape[1]) 
    
    # 1. Prep - build circuits
    buffer,  e0   = dot_2D_prep(A, B, eval_cplex_part, sim, debug)
    if debug:
        qubits  = buffer[0]['qc'].num_qubits
        print (f'DBG: Dot-2D for {len(buffer)} circuits Prep time: {e0:.4f}s Qubits/circuit: {qubits}')

    # 2. Execute
    if __dot_optim == 'buffer':
        all_counts, e1 = buffer_sim(buffer) # Buffer queue O(N^3)
    else :
        # Super circuit stacking respecting various bounds: single row, column, Strassen O(N^2.8), ...
        all_counts, e1 = executor.simulate_stack(buffer, __dot_optim, A.shape[0], shots=__dot_sim_shots)
    
    if debug:
        print (f'DBG: Dot-2D for {len(buffer)} circuits Sim time: {e1:.4f}s Sim Type:{__dot_sim_type} Backend: {__dot_backend}')
    
    # 3. Post process counts
    C = buffer_post_proc (buffer, all_counts)
    
    return C.reshape(A.shape[0], B.shape[1])

def resize_power2 (arr):
    """ Resize a 1-D array to the next higher power of 2 (pad with zero) """
    # Get the length of the original array
    original_length = len(arr)

    # Calculate the next power of 2
    power_of_2 = 1
    while power_of_2 < original_length:
        power_of_2 *= 2

    # Calculate the number of zeros to pad
    padding_amount = power_of_2 - original_length

    # Pad the array with zeros
    return np.pad(arr, (0, padding_amount), 'constant', constant_values=0)
    
def is_power_of_two(n):
    """Checks if a number is a power of two."""
    return n > 0 and (n & (n - 1) == 0)

def validate (arr):
    """ Validate arr is a power of 2 & resize (pad w/ zero) if not """
    # Note: min size must be 2. If len = 1 (is a power of 2)
    if len(arr) == 1:
        return np.pad(arr, (0, 1), 'constant', constant_values=0)
        
    return arr if is_power_of_two(len(arr)) else resize_power2 (arr)

# Add a classic register and measure the 1st qubit ancilla    
def add_measurement(qc, qubit=0):
    qc.add_register(ClassicalRegister(1))
    qc.measure (qubit,0)
    return qc

def add (A, B, shots=16384, sim=False, debug=False):
    """
    Add 2 Matrices A, B or scalars (a,b)
    """
    if np.isscalar(A) and np.isscalar(B):
        return sum_scalar (A, B, shots=shots, sim=sim) 
    elif (isinstance(A, np.ndarray) and A.ndim == 2) \
        and (isinstance(B, np.ndarray) and B.ndim == 2):
        return sum_mat (A, B, shots, debug)
    raise ValueError(f'Add: Invalid type(s) {type(A)} {type(B)}')
    
def sum_scalar (a, b, shots=16384, sim=False):
    """
    Add two reals (a,b) using the HT using {a,b} dot {1,1}
    """
    v1 = np.array([a,b])
    v2 = np.array([1,1])
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    #print (f'v1={v1} n1={n1} V1{v1/n1} v2={v2} n2={n2} V2={v2/n2}')
    qc = inner_1D (v1/n1, v2/n2, sim=sim)
    return qc * n1 * n2 if sim else {'qc': qc , 'Nf': (n1*n2) , 'norm-a': n1, 'norm-b': n2}

def sum_mat (A, B, shots=16384, debug=False):
    """
    Add 2 matrices A,B element-wise using the HT
    """
    C           = np.empty(A.shape[0] * B.shape[1]) 
    buffer      = []
    
    # Reshape using bcast rules if shapes don't match
    # https://numpy.org/doc/stable/user/basics.broadcasting.html
    if not (A.shape == B.shape) :
        #raise ValueError(f'Shapes for A,B don\'t match {A.shape} vs {B.shape}')
        B = np.broadcast_to(B, A.shape)
    
    # 1. prep
    start_time  = time.time()
    for i in range (len(A)) :
        for j in range (len(B[0])) :
            buffer.append(sum_scalar(A[i][j], B[i][j]))
    e0  = time.time() - start_time
    
    # 2. simulation
    all_counts, elapsed = buffer_sim(buffer)
    if debug:
        print (f'Matrix SUM Shapes {A.shape} Time Prep: {e0:.2f}s Sim: {elapsed:.2f}s')
     
    # 3. Post proc
    C   = buffer_post_proc(buffer, all_counts)
    return C.reshape(A.shape[0], B.shape[1]) 
