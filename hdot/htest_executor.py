import qiskit, math
import qiskit.quantum_info as qi
from qiskit import QuantumRegister, ClassicalRegister, QuantumCircuit
from qiskit.compiler import transpile
from qiskit_aer import AerSimulator
from qiskit.result import marginal_counts
import time
import htest_stacker as stacker

__IS_QISKIT_1 = '1.4' in qiskit.__version__ 

if __IS_QISKIT_1 :
    # Qiskit 1.4.3
    from qiskit.primitives import Sampler, StatevectorSampler
else :
    # Qiskit 2.x
    from qiskit_ibm_runtime import SamplerV2 as Sampler

"""
Simulation helper tool
"""

# Transpile and Simulate a single circuit. Ultra inefficient    
def simulate(circuit, shots):
    """
    A function that will measure the ancillary qubit and average it
    returns the <sigma_z> of the measurements on the ancilla alone.
    """
    simulator = AerSimulator()
    transp    = transpile(circuit, backend=simulator)
    job       = simulator.run(transp, backend=simulator, shots = shots)
    result    = job.result()
    counts    = result.get_counts()
    
    return counts, shots

# Slowest: Base Time: 2.08(0.27)s
def simulate_aer (circs, shots, device, transpilation=True) :
    simulator = AerSimulator(device=device)
    
    # QTime:1.67(0.11)s parallel exec: Use all available CPU cores, Run up to 10 experiments in parallel
    #simulator.set_options(max_parallel_threads=0, max_parallel_experiments=10 )
    
    # QTime:2.13(0.09)s Alternatively, use a ThreadPoolExecutor
    simulator.set_options(executor=ThreadPoolExecutor(max_workers=100), max_job_size=1) 
    
    if transpilation :
        transp  = transpile(circs, backend=simulator)
    else:
        transp  = circs
        
    job       = simulator.run(transp, backend=simulator, shots = shots)
    result    = job.result()
    #counts    = [result.get_counts(qc) for qc in circs]
    counts    = [{int(key, 2): value / shots for key, value in result.get_counts(qc).items()} for qc in circs]
    return counts 
 
# Sampler  (faster than Aer) - 2nd fastest   
def simulate_sampler (circs, shots, device, backend_name=None) :
    import sys
    if not __IS_QISKIT_1 :
        sys.path.insert(0, "../../../lib") 
        import hw_tools as hw
    
    # Run in HW Qiskit 2.x only
    if backend_name != None:
        if __IS_QISKIT_1 :
            raise ValueError(f'Qiskit 2 required. Got {qiskit.__version__}')
        else :
            # DBG: Dot-2D for 16 circuits Prep time: 0.1904s Sim time: 99.6307s Sim Type:sampler Backend: least_busy
            result = hw.sample_circuits(circs, backend_name, shots)
    else :
        # Simulate Sampler: Transpilation eats most of the exec time
        if __IS_QISKIT_1 :
            # DBG: Dot-2D for 16 circuits Prep time: 0.1915s Sim time: 0.0478s Sim Type:sampler Backend: None
            sampler   = Sampler() 
        else :
            from qiskit_ibm_runtime import Session
            backend   = AerSimulator()
            sampler   = Sampler(mode=Session(backend=backend)) 
            # DBG: Dot-2D for 16 circuits Prep time: 0.1923s Sim time: 2.9824s Sim Type:sampler Backend: None
            circs     = hw.transpile_circuits (circs, backend)
            
        job     = sampler.run(circs, shots=shots)
        result  = job.result() # blocks
    
    if __IS_QISKIT_1 :
        # [{0: np.float64(0.49554443359375), 1: np.float64(0.50445556640625)},
        counts = [result.quasi_dists[i] for i in range(len(circs))]
    else:
        # [{'0': 5790, '1': 10594},...
        counts = [result[i].data[f'c{i}'].get_counts() for i in range(len(result))]
        # [{1: 0.49774169921875, 0: 0.50225830078125}, 
        counts = [{int(k): v/shots for k, v in d.items()} for d in counts]

    #print (counts)
    return counts

# Fastest - mean time: 0.39(0.03)s
def simulate_svs (circs, shots=16384, device='statevector', qubits=[0]):
    """
    Returns: Probabilities for each Hadamard test block
    """
    # Simulate an array of HT circuits using SV evolution
    all_probs = []
    for qc in circs:
        sv      = qi.Statevector(qc.remove_final_measurements(inplace=False)) #, method=device)
        
        # Deterministic (ideal - exact)
        if shots == 0 :
            probs   = sv.probabilities(qubits)
        else:
            # Probabilistic noiseless, missing keys possible
            s_counts = sv.sample_counts(shots, qubits)
            P0 = s_counts['0']/shots if '0' in s_counts else 0
            P1 = s_counts['1']/shots if '1' in s_counts else 0
            probs = {0: P0 , 1: P1}
            
        all_probs.append({0: probs[0], 1: probs[1]})
    return all_probs

def buffer_sim (buffer, mode='sv-evolve', shots=16384, backend=None, device='CPU'):
    """
    Simulate a buffer of HT circuits
    """
    # Sim batch: get circs using a list comprehension with .get() for safety
    circs     = [d.get('qc') for d in buffer]  #.004s
    
    # For sim type != sv.evolve need to add measurements
    if mode != 'sv-evolve' :
        for qc in circs :
            add_measurement(qc)
    
    # FAST: Dot2D for 16 circuits Prep: 0.2369 Sim: 0.0552s
    start_time = time.time()
    if mode == 'sv-evolve' :
        # Ideal (noiseless) shots are ignored.
        all_probs = simulate_svs (circs, shots, device)
    elif mode == 'aer' :
        # This is taking 4.2h in a 120x4 dataset
        # Shape A:(10, 4) B:(4, 4) C:(10, 4) QTime:2.59s CTime:0.000018s
        all_probs = simulate_aer (circs, shots, device)# must traspile , transpilation=False
    elif mode == 'sampler' :
        # Shape A:(10, 4) B:(4, 4) C:(10, 4) QTime:0.65s CTime:0.000021s
        all_probs = simulate_sampler (circs, shots, device, backend_name=backend)
    else :
        raise ValueError(f"Invalid simulation type {__dot_sim_type}.")
        
    e1 = time.time() - start_time
    return all_probs, e1

def simulate_single_row(circuit_list, shots):
    master      = stacker.stack_single_row(circuit_list)
    #print (master)
    counts, _   = simulate ([master], shots)
    probs       = stacker.extract_singleline_probs(counts, len(circuit_list))
    return probs

def simulate_single_column(circuit_list, shots):
    master      = stacker.stack_single_column(circuit_list)
    #print (master)
    counts, _   = simulate ([master], shots)
    probs       = stacker.extract_singleline_probs(counts, len(circuit_list))
    return probs

def simulate_n_squared_balanced(circuit_list, N, shots):
    master      = stacker.stack_n_squared_balanced(circuit_list, N)
    #print (master)
    counts, _   = simulate ([master], shots)
    probs       = stacker.extract_singleline_probs(counts, len(circuit_list))
    return probs

# This is not working yet. Works for 2x2 but fails 4x4 and later ...
def simulate_stack (buffer, mode, N, shots=16384):
    """
    Stacks a list of N*M existing Hadamard test circuits horizontally.
    Args:
        buffer: List of NxN HT circuit metadata objects
        N : Number of rows of the Matrix
    LIMIT LOGIC:
    This stacker respects the Strassen bound O(N^2.807). 
    Since each block is O(N), the horizontal capacity 'k' is:
    k * N <= N^2.807  =>  k <= N^1.807.
    
    Returns: Probabilities for each hadamard test block
    """
    e0 = time.time()
    circuit_list    = [d.get('qc') for d in buffer]  
    
    if mode == 'single-row':
        probs = simulate_single_row(circuit_list, shots)
    elif mode == 'single-column':
        probs = simulate_single_column(circuit_list, shots)
    elif mode == 'n_squared_balanced':
        probs = simulate_n_squared_balanced(circuit_list, N, shots)
    else:
        raise ValueError(f'Unimlemented {mode}')
        
    return probs, (time.time() - e0)
    

    