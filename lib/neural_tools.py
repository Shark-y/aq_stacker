import numpy as np

def is_valid_density_matrix(dm_obj):
    """
    Checks if a Qiskit DensityMatrix object represents a valid density matrix.

    Args:
        dm_obj (DensityMatrix): The DensityMatrix object to validate.

    Returns:
        bool: True if the DensityMatrix is valid, False otherwise.
    """
    data = dm_obj.data

    # 1. Check for Hermiticity
    if not np.allclose(data, data.conj().T):
        print("Error: Matrix is not Hermitian.")
        return False

    # 2. Check for positive semidefiniteness
    eigenvalues = np.linalg.eigvalsh(data)  # eigvalsh for Hermitian matrices
    if not np.all(eigenvalues >= -1e-9):  # Allow for small numerical errors
        print("Error: Matrix is not positive semidefinite (has negative eigenvalues).")
        return False

    # 3. Check for unit trace
    if not np.isclose(np.trace(data), 1.0):
        print("Error: Trace of the matrix is not 1.")
        return False

    return True

    
def mat_reshape (arr, size):
    # Flatten the array     
    flat_arr = arr.flatten()
    
    # Determine the size of the square matrix
    target_size = size * size
    
    if len(flat_arr) < target_size:
        # Pad with zeros or other desired value
        padded_arr = np.pad(flat_arr, (0, target_size - len(flat_arr)), 'constant', constant_values=0)
    else:
        # Truncate if the flattened array is larger than desired square
        padded_arr = flat_arr[:target_size]

    # Reshape to a square matrix
    return padded_arr.reshape(size, size)

# To reshape a NumPy array of shape (30, 4) to (32, 4) and pad the new rows with zeros, the numpy.pad function can be utilized
def pad_array (arr, target_shape) :
    # Calculate the padding needed for each dimension
    # For the first dimension (rows), we need to add 2 rows at the end (32 - 30 = 2)
    # For the second dimension (columns), no padding is needed (4 - 4 = 0)
    pad_width = ((0, target_shape[0] - arr.shape[0]), (0, 0))

    # Pad the array with zeros
    return np.pad(arr, pad_width=pad_width, mode='constant', constant_values=0)
