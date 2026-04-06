# MNIST Tools
import torch # the library
import torch.nn as nn # neural network modules - CNNs, RNNs, Linear
import torch.optim as optim # optimizers like SGD, Adam etc
import torch.nn.functional as F # Activation Functions
from torch.utils.data import DataLoader, TensorDataset, Subset # helps load data, make batches
import torchvision
import torchvision.datasets as datasets #datasets on pytorch
from torchvision.datasets import MNIST
import torchvision.transforms as transforms # helps transfrom datasets
import numpy as np
import math
from qiskit.quantum_info import DensityMatrix, Operator
from pathlib import Path
import os, time, sys
import unitary

class Flatten(object):
    """
    Custom transform to flatten a tensor.
    """
    def __call__(self, tensor):
        """
        Args:
            tensor (torch.Tensor): Tensor to be flattened.

        Returns:
            torch.Tensor: Flattened tensor.
        """
        return torch.flatten(tensor)
        # Alternatively, for a more explicit flattening to a 1D tensor:
        # return tensor.view(-1)
"""
class L2Normalize(torch.nn.Module):
    def __init__(self, dim=0, eps=1e-12):
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x):
        return x / (x.norm(p=2, dim=self.dim, keepdim=True).clamp(min=self.eps))

    def __repr__(self):
        return self.__class__.__name__ + f'(dim={self.dim}, eps={self.eps})'    
"""
"""
class L2Normalize(object):
    ""
    L2 Normalizes a tensor image.
    ""
    def __call__(self, tensor):
        # Calculate the L2 norm for each image (across all pixels/channels)
        # Keep dimensions for broadcasting during division
        norm = torch.norm(tensor, p=2, dim=[0, 1, 2], keepdim=True) 
        # Handle potential division by zero for all-zero images
        return tensor / (norm + 1e-6) 
"""
# Custom L2 normalization transform
def l2_normalize_transform(tensor):
    # F.normalize expects a tensor with channels as the first dimension
    # For a 1x28x28 MNIST image, we can view it as a batch of 1 image (BxCxHxW) 
    # or specify the dimension to normalize over. 
    # Normalizing over dim 0 (channel dim) for a single image will normalize the entire 1x28x28 tensor as one vector.
    # Alternatively, flatten and then normalize if treating the image as a single vector.
    
    # Normalizing the entire image as a single vector:
    # Flatten the tensor first, then normalize. This gives the norm of the entire 784-pixel vector = 1.
    flattened_tensor = tensor.view(-1)
    normalized_tensor = F.normalize(flattened_tensor, p=2, dim=0)
    # Reshape back to the original image shape (1, 28, 28)
    return normalized_tensor.view(tensor.shape)

# Do a Hilbert-schmidt transform on a tensor to make it a valid density matrix 
def zscore_hs_transform(tensor, shape=(32,32)):
    rho     = hilbert_schmidt(tensor.numpy().reshape(shape))
    tensor1 = torch.from_numpy(rho).view(tensor.shape)
    return tensor1

def hilbert_schmidt_symmetrized(mat):
    # 1. Row correlations (what you have now)
    rho_rows = mat.dot(mat.conj().T)
    rho_rows = rho_rows / np.trace(rho_rows)
    
    # 2. Column correlations (captures vertical strokes/slants)
    rho_cols = mat.conj().T.dot(mat)
    rho_cols = rho_cols / np.trace(rho_cols)
    
    # 3. Symmetrize by averaging
    return (rho_rows + rho_cols) / 2

def zscore_hs_transform_sym(tensor, shape=(32,32)):
    # Reshape the tensor to its 2D image form
    mat = tensor.numpy().reshape(shape)
    
    # Apply the symmetrized Hilbert-Schmidt mapping
    rho_sym = hilbert_schmidt_symmetrized(mat)
    
    # Convert back to torch and match original tensor shape
    return torch.from_numpy(rho_sym).view(tensor.shape)
    
def unitary_svd_transform(tensor, shape=(32,32)):
    rho     = unitary.svd_unitary(tensor.numpy().reshape(shape))
    # Set options to print the full array without truncation or wrapping
    #np.set_printoptions(threshold=sys.maxsize, linewidth=np.inf)    
    tensor1 = torch.from_numpy(rho).view(tensor.shape)
    return tensor1

def unitary_qr_transform(tensor, shape=(32,32)):
    rho     = unitary.qr_unitary(tensor.numpy().reshape(shape))
    tensor1 = torch.from_numpy(rho).view(tensor.shape)
    return tensor1
    
# https://docs.pytorch.org/vision/stable/generated/torchvision.transforms.Resize.html
# new_size: Desired output size or (h,w)
# Note: flatten operates within the neural network's architecture.
def load_datasets(new_size=28, normalize=False, norm='z-score' , shuffle=False, debug=False):
    t0 = time.time()

    # cache dir
    root = str(Path.home()) + os.sep + 'datasets' 
    
    # Define the transformations, including resizing and converting to a PyTorch Tensor
    t = []
    if new_size != 28 :
        t.append (transforms.Resize(new_size))
    
    # This will scale the pixel values from the range \[0, 255] to \[0, 1]    
    t.append(transforms.ToTensor())

    #if flatten :
    #    t.append(Flatten())
        
    # transforms.Normalize in PyTorch does not normalize the entire dataset at once. Instead, it normalizes each individual image (or tensor) as it is processed by the data loading pipeline.
    # This transformation is applied to each image after it has been loaded and converted to a PyTorch tensor
    # Per-Image Application: Normalize
    if normalize :
        if norm == 'L2' :
            #t.append(L2Normalize(dim=0))   # Apply L2 normalization along dimension 0 (e.g., channel-wise)
            #t.append(L2Normalize())
            t.append(l2_normalize_transform)
        elif norm == 'z-score' :
            # Gaussian, Bell curve Z-score
            t.append(transforms.Normalize((0.1307,), (0.3081,)))
        elif norm == 'z-score-hs':
            t.append(transforms.Normalize((0.1307,), (0.3081,)))
            t.append(zscore_hs_transform)
        elif norm == 'z-score-hs-sym':
            t.append(transforms.Normalize((0.1307,), (0.3081,)))
            t.append(zscore_hs_transform_sym)
        elif norm == 'unitary-svd':
            t.append(transforms.Normalize((0.1307,), (0.3081,)))
            t.append(unitary_svd_transform)
        elif norm == 'unitary-qr':
            t.append(transforms.Normalize((0.1307,), (0.3081,)))
            t.append(unitary_qr_transform)
        else :
            raise ValueError(f'Invalid input prep {norm}.')

    transform = transforms.Compose(t)

    # Get the training dataset
    train_dataset = torchvision.datasets.MNIST(
        root=root,  # Directory to store the downloaded data
        train=True,      # Specify that we want the training dataset
        download=True,   # Download the dataset if not already present
        transform=transform # Apply the defined transformations
    )

    # Get the testing dataset
    test_dataset = torchvision.datasets.MNIST(
        root=root,
        train=False,     # Specify that we want the test dataset
        download=True,
        transform=transform
    )
    if shuffle :
        # 2. Generate new, random indices
        # This creates a tensor of indices from 0 to len(train_dataset) in a random order
        shuffled_indices        = torch.randperm(len(train_dataset))

        # 3. Create a shuffled subset
        shuffled_train_dataset  = Subset(train_dataset, shuffled_indices)
        train_dataset           = shuffled_train_dataset
    
    t1 = time.time() 
    if debug:
        print (f'Load time: {(t1-t0):.2f}s Size:{new_size} Normalize: {normalize} Shuffle: {shuffle} Transforms: {transform}')
    return train_dataset, test_dataset

    
def get_dataset_xy(mydataset, size=None):
    # Ultra inefficient
    x = []
    y = []
    for index, (img, lbl) in enumerate(mydataset):
        if size is not None and index > size - 1 :
            break
        img1d   = img.numpy().flatten().astype(np.float64)
        x.append(img1d)
        y.append (lbl)
    return np.array(x), np.array(y)
    
    """ This will not apply the transformation. Don't use
    if isinstance(mydataset, torch.utils.data.dataset.Subset):
        return mydataset.dataset.data.numpy(), mydataset.dataset.targets.numpy()
    else:
        return mydataset.data.numpy(), mydataset.targets.numpy()        
    """
    
# Example usage:
# Assuming 'image' is your grayscale image as a NumPy array
# image = flat 1D array of pixels
def normalize_image(image):
  """Normalizes a grayscale image using z-score normalization.

  Args:
    image: A NumPy array representing the grayscale image.

  Returns:
    A NumPy array of the normalized image.
  """
  mean  = np.mean(image)
  std   = np.std(image)
  normalized_image = (image - mean) / std
  return normalized_image


# For display after standarizatiom
# standardized_image = flat 1D array of pixels
def rescale_image (standardized_image):
    # Assuming 'standardized_image' is your image with negative values
    image_min = standardized_image.min()
    image_max = standardized_image.max()
    rescaled_image = (standardized_image - image_min) / (image_max - image_min)
    return rescaled_image
    

# From the Hilbert-Schmidt metric. Qiskit quantuminfo _random_density_hs
# @ c:\Users\vsilva\.conda\envs\tomo-1\Lib\site-packages\qiskit\quantum_info\states\random.py
def hilbert_schmidt(mat) :    
    mat = mat.dot(mat.conj().T)
    return mat / np.trace(mat)

# Convert to Qiskit DensityMatrix
# vec: float 1D array of pixels [0-1] - unnormalized
def vec_to_density_matrix (vec) :
    size      = int(math.sqrt(len(vec))) # all same size
    #x_scaled  = rescale_image(normalize_image(image))
    x_scaled  = normalize_image(vec)
    return DensityMatrix(hilbert_schmidt(x_scaled.reshape(size, size)))

def is_valid_density_matrix(M):
    return DensityMatrix(M).is_valid()
    

