import os
import numpy as np
from sklearn.datasets import fetch_olivetti_faces

IMAGE_SHAPE = (64, 64)
N_PEOPLE = 40

def fetch_olivetti_data():
    """Fetches the 400x4096 Olivetti faces matrix, 64x64 images, and person IDs"""
    dataset = fetch_olivetti_faces(shuffle=False)
    X = dataset.data.astype(np.float64)
    images = dataset.images.astype(np.float64)
    targets = dataset.target.astype(int)
    return X, images, targets

def save_dataset(X, images, targets, filepath):
    """Deletes any existing .npz file and saves the Olivetti dataset"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    if os.path.exists(filepath):
        os.remove(filepath)
    np.savez_compressed(filepath, X=X, images=images, targets=targets)

def load_dataset(filepath):
    """Loads the frozen Olivetti dataset from an .npz archive"""
    data = np.load(filepath)
    return data["X"], data["images"], data["targets"]

def center_data(X):
    """Subtracts the mean face across all samples and returns centered data and the mean face"""
    mean_face = np.mean(X, axis=0)
    return X - mean_face, mean_face