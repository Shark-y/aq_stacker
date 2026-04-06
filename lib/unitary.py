import numpy as np
import sys
from numpy.linalg import svd

    
def svd_unitary(matrix_A):
    """
    Calculates the unitary matrix U that is closest to the general matrix A.
    Returns U as a numpy array.
    """
    U_svd, s, Vh_svd = svd(matrix_A)
    U_closest = U_svd @ Vh_svd
    return U_closest

    
def qr_unitary(matrix):
  """
  Converts a square matrix to a unitary matrix using QR decomposition.

  Args:
    matrix (np.ndarray): The square matrix to convert.

  Returns:
    np.ndarray: A unitary matrix derived from the input matrix.
  """
  if matrix.shape[0] != matrix.shape[1]:
    raise ValueError("Input matrix must be square.")

  q, r = np.linalg.qr(matrix)
  return q

# Extremely ineficcient
def is_unitary (unitary_matrix, num_rows, rtol=1e-03, atol=1e-03):
    identity_check = unitary_matrix @ unitary_matrix.conj().T
    #np.set_printoptions(threshold=sys.maxsize, linewidth=np.inf)    
    return np.allclose(identity_check, np.eye(num_rows), rtol, atol)
    
def skew_hermitian_A(G, W):
    """
    Forms a skew-Hermitian matrix A from complex matrices G and W
    using the formula A = G* @ W - W* @ G.

    Parameters:
    G (np.ndarray): A complex matrix (must be compatible for multiplication with W).
    W (np.ndarray): A complex matrix (must be compatible for multiplication with G).

    Returns:
    np.ndarray: The resulting skew-Hermitian matrix A.
    """
    # Calculate G_dagger (conjugate transpose of G)
    G_dagger = G.conj().T
    # Calculate W_dagger (conjugate transpose of W)
    W_dagger = W.conj().T

    # Perform matrix multiplication using the '@' operator
    term1 = G_dagger @ W
    term2 = W_dagger @ G

    # Compute A = G_dagger @ W - W_dagger @ G
    A = term1 - term2

    return A

def cayley_transform(A , lamb=2):
    """
    Calculates the Cayley transform of a matrix A: C(A) = (I - A) @ (I + A)^-1
    
    Parameters:
    A (numpy.ndarray): An n x n matrix. 
                       Must satisfy that (I + A) is invertible.

    Returns:
    numpy.ndarray: The Cayley transform of A.
    """
    n = A.shape[0]
    I = np.eye(n)  # Identity matrix
    
    # Check for invertibility of (I + A) might be useful, but numpy.linalg.solve handles errors
    
    # Compute (I + A)
    I_plus_A = I + (lamb/2)*A
    
    # Compute (I - A)
    I_minus_A = I - (lamb/2)*A
    
    # Calculate the inverse of (I + A) and perform matrix multiplication
    # np.linalg.solve is often preferred over np.linalg.inv for numerical stability
    # B = (I + A)^-1 @ (I - A) is another form, the order depends on the definition used.
    # The common definition is C(A) = (I - A) @ inv(I + A)
    
    # More numerically stable way to compute M @ inv(N): use solve(N, M.T).T
    # Result = (I - A) @ inv(I + A)
    # x = solve(I + A, (I - A).T).T
    
    # Or simply:
    try:
        inv_I_plus_A = np.linalg.inv(I_plus_A)
        
        # In https://en.wikipedia.org/wiki/Cayley_transform
        C_A = I_minus_A @ inv_I_plus_A
        
        # Equation (8) https://cbmm.mit.edu/sites/default/files/publications/1612.05231.pdf
        #C_A = inv_I_plus_A @ I_minus_A
        
        return C_A
    except np.linalg.LinAlgError:
        print("Error: Matrix (I + A) is singular. Cannot compute Cayley transform.")
        return None
