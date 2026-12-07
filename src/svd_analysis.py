import numpy as np
import pandas as pd


def compute_svd(X_centered):
    """Computes the compact SVD of the mean-centered data matrix"""
    U, s, Vt = np.linalg.svd(X_centered, full_matrices=False)
    return U, s, Vt

def compute_variance_table(s):
    """Computes singular values, m_l and squared variance explained"""
    ranks = np.arange(1, len(s) + 1)
    m_l = np.cumsum(s) / np.sum(s)
    var_explained = np.cumsum(s ** 2) / np.sum(s ** 2)
    return pd.DataFrame({"Rank": ranks,"Singular Value": s,"m_l": m_l,"Variance Explained": var_explained})

def find_rank_for_threshold(values, threshold):
    """Returns the smallest 1-based rank where cumulative values reach threshold"""
    return int(np.searchsorted(values, threshold) + 1)

def extract_eigenfaces(Vt, n_components=5, image_shape=(64, 64)):
    """Reshapes the first n_components rows of Vt into 2D eigenface images"""
    return Vt[:n_components].reshape((n_components, *image_shape))

def project_svd(U, s, rank):
    """Projects samples onto the top rank SVD modes"""
    return U[:, :rank] * s[:rank]

def reconstruct_faces(U, s, Vt, mean_face, rank):
    """Reconstructs the face matrix from the top rank singular values"""
    return mean_face + (U[:, :rank] * s[:rank]) @ Vt[:rank, :]