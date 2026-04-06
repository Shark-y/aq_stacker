import math
from qiskit import QuantumRegister, ClassicalRegister, QuantumCircuit

# This one doesn't work right (No need for this). Will remove soon.
def stack_strassen(circuit_list, N):
    """
    Stacks a list of N*M existing Hadamard test circuits horizontally.
    Args:
        buffer: List of NxN HT circuit metadata objects. {'qc': circuit(i), 'Nf': norm-factor,...}
        N : Number of rows of the Matrix
    
    LIMIT LOGIC:
    This stacker respects the Strassen bound O(N^2.807). 
    Since each block is O(N), the horizontal capacity 'k' is:
    k * N <= N^2.807  =>  k <= N^1.807.
    
    This is based on the Strassen Rank-7 decomposition of a 2x2 matrix 
    tensor, which is the most aggressive 'realistic' bound for 
    non-galactic implementations.
    """
    if not circuit_list:
        return None
        
    k_limit         = max(1, int(math.pow(N, 1.8077)))
    qubits_per_test = circuit_list[0].num_qubits
    total_tests     = len(circuit_list)
    
    num_rows        = math.ceil(total_tests / k_limit)
    total_qubits    = num_rows * qubits_per_test
    
    # Initialize the master circuit with qubits
    master_qc = QuantumCircuit(total_qubits)
    
    for i, sub_qc in enumerate(circuit_list):
        row_idx = i // k_limit
        q_start = row_idx * qubits_per_test
        q_end   = q_start + qubits_per_test
        
        # 1. Add a unique 1-bit Classical Register for this specific test
        # We name it 'res_i' to keep the results distinct in the counts dictionary
        c_reg = ClassicalRegister(1, name=f"res_{i}")
        master_qc.add_register(c_reg)
        
        # 2. Append the Hadamard test logic
        master_qc.append(sub_qc.to_instruction(), range(q_start, q_end))
        
        # 3. Measure the ancilla (assuming ancilla is the first qubit '0' in your block)
        # We map qubit 'q_start' to the new classical register 'c_reg'
        master_qc.measure(q_start, c_reg[0])
    
        # 4. RESET the ancilla so the NEXT block in this row starts at |0>
        master_qc.reset(q_start)
        
    return master_qc

# O (N^3) least qubits
def stack_single_row(circuit_list):
    """
    Stacks all Hadamard test circuits horizontally in ONE row.
    Uses only 'qubits_per_test' total qubits.
    """
    if not circuit_list:
        return None
        
    # All tests will share the same physical qubits
    qubits_per_test = circuit_list[0].num_qubits
    total_tests = len(circuit_list)
    
    # Initialize master circuit with only one 'row' of qubits
    master_qc = QuantumCircuit(qubits_per_test)
    
    # We add one classical register per test to extract individual P0/P1
    for i, sub_qc in enumerate(circuit_list):
        # 1. Add a unique 1-bit Classical Register for this specific test
        c_reg = ClassicalRegister(1, name=f"res_{i}")
        master_qc.add_register(c_reg)
        
        # 2. Append the Hadamard test logic to the SAME qubit range (0 to qubits_per_test-1)
        master_qc.append(sub_qc.to_instruction(), range(qubits_per_test))
        
        # 3. Measure the ancilla (qubit 0) into its dedicated classical bit
        master_qc.measure(0, c_reg[0])
    
        # 4. CRITICAL: Reset ALL qubits in the register to |0> 
        # so the next test in the row starts with a clean slate
        master_qc.reset(range(qubits_per_test))
        
    return master_qc

# O(N) - lots of qubits
def stack_single_column(circuit_list):
    """
    Stacks all Hadamard test circuits vertically in ONE column.
    Uses (N^2 * qubits_per_test) total qubits.
    """
    if not circuit_list:
        return None
        
    qubits_per_test = circuit_list[0].num_qubits
    total_tests = len(circuit_list)
    
    # Each test gets its own unique qubits
    total_qubits = total_tests * qubits_per_test
    master_qc    = QuantumCircuit(total_qubits)
    
    for i, sub_qc in enumerate(circuit_list):
        # Calculate the unique qubit range for this specific test
        q_start = i * qubits_per_test
        q_end   = q_start + qubits_per_test
        
        # 1. Add a unique 1-bit Classical Register
        c_reg = ClassicalRegister(1, name=f"res_{i}")
        master_qc.add_register(c_reg)
        
        # 2. Append the logic to the unique qubit range
        master_qc.append(sub_qc.to_instruction(), range(q_start, q_end))
        
        # 3. Measure the specific ancilla for THIS test (the first qubit in its range)
        master_qc.measure(q_start, c_reg[0])
        
        # Note: No 'reset' needed here because qubits are not being reused!
        
    return master_qc

# O(N^2) Balanced
def stack_n_squared_balanced(circuit_list, N):
    """
    Stacks N^2 tests into N rows and N columns.
    Each row runs N tests sequentially (O(N*N) total complexity).
    Total Qubits: N * qubits_per_test
    Total Depth:  N * depth_per_test
    """
    if not circuit_list:
        return None
        
    qubits_per_test = circuit_list[0].num_qubits
    total_tests = len(circuit_list) # Should be N^2
    
    # We use exactly N parallel rows
    num_rows = N
    total_qubits = num_rows * qubits_per_test
    
    master_qc = QuantumCircuit(total_qubits)
    
    for i, sub_qc in enumerate(circuit_list):
        # row_idx: which of the N parallel lanes
        # col_idx: which position in the sequential chain
        row_idx = i // N
        col_idx = i % N
        
        q_start = row_idx * qubits_per_test
        q_end   = q_start + qubits_per_test
        
        # 1. Map to unique result bit
        c_reg = ClassicalRegister(1, name=f"res_{i}")
        master_qc.add_register(c_reg)
        
        # 2. Append to its assigned row
        master_qc.append(sub_qc.to_instruction(), range(q_start, q_end))
        
        # 3. Measure into its unique bit
        master_qc.measure(q_start, c_reg)
        
        # 4. Reset the row if another test is coming in this specific lane
        if col_idx < (N - 1):
            master_qc.reset(range(q_start, q_end))
            
    return master_qc

def extract_singleline_probs(counts, total_tests):
    """
    Parses Qiskit counts like {'1 1 0 1': 5624, ...} into 
    [{0: p, 1: p}, {0: p, 1: p}, ...] in the correct order.
    """
    shots = sum(counts.values())
    # Initialize a results list for each of the 4 tests
    test_results = [{"0": 0, "1": 0} for _ in range(total_tests)]

    for bitstring, count in counts.items():
        # 1. Remove spaces: '1 1 0 1' -> '1101'
        # 2. Reverse: bit 0 (res_0) is at index 0
        bits = bitstring.replace(" ", "")[::-1]
        
        for i in range(total_tests):
            bit_val = bits[i] # This will be '0' or '1'
            test_results[i][bit_val] += count

    # Convert raw counts to probabilities
    probs_list = []
    for test in test_results:
        probs_list.append({
            0: test["0"] / shots,
            1: test["1"] / shots
        })

    return probs_list

