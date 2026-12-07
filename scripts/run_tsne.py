import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src import (load_dataset,center_data,compute_svd,project_svd,compute_tsne,select_non_overlapping_indices,plot_tsne_scatter,plot_tsne_archipelago)

DATA_PATH = os.path.join("data", "raw", "olivetti_faces.npz")
PLOT_SCATTER = os.path.join("results", "plots", "fig7_tsne_scatter.png")
PLOT_ARCHIPELAGO = os.path.join("results", "plots", "fig8_tsne_archipelago.png")

def main():
    """Runs SVD pre-reduction + 2D t-SNE and generates scatter and archipelago plots"""
    X, images, targets = load_dataset(DATA_PATH)
    X_centered, _ = center_data(X)
    U, s, _ = compute_svd(X_centered)
    X_svd = project_svd(U, s, rank=50)
    coords = compute_tsne(X_svd, n_components=2, perplexity=15, random_state=42)
    selected_idx = select_non_overlapping_indices(coords, min_dist_fraction=0.055)
    plot_tsne_scatter(coords, targets, PLOT_SCATTER)
    plot_tsne_archipelago(coords, images, selected_idx, PLOT_ARCHIPELAGO)
    print(f"SVD input shape        : {X_svd.shape}")
    print(f"t-SNE embedding shape  : {coords.shape}")
    print(f"Archipelago thumbnails : {len(selected_idx)} / {len(coords)}")
    print(f"Saved plots            : {PLOT_SCATTER}, {PLOT_ARCHIPELAGO}")


if __name__ == "__main__":
    main()