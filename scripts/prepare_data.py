import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import numpy as np
from src import fetch_olivetti_data, save_dataset, plot_sample_faces

DATA_PATH = os.path.join("data", "raw", "olivetti_faces.npz")
PLOT_PATH = os.path.join("results", "plots", "fig1_sample_faces.png")

def main():
    """Fetches the Olivetti dataset, saves it locally, and plots sample faces"""
    X, images, targets = fetch_olivetti_data()
    save_dataset(X, images, targets, DATA_PATH)
    plot_sample_faces(images, targets, PLOT_PATH)
    print(f"Data matrix shape : {X.shape}")
    print(f"Images shape      : {images.shape}")
    print(f"Unique people     : {len(np.unique(targets))}")
    print(f"Pixel range       : {X.min():.4f} to {X.max():.4f}")
    print(f"Saved dataset     : {DATA_PATH}")
    print(f"Saved plot        : {PLOT_PATH}")

if __name__ == "__main__":
    main()