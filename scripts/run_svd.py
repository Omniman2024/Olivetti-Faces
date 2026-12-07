import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import numpy as np
from src import (IMAGE_SHAPE,load_dataset,center_data,compute_svd,compute_variance_table,find_rank_for_threshold,extract_eigenfaces,reconstruct_faces,plot_svd_variance_curve,plot_eigenfaces,plot_svd_reconstructions)

DATA_PATH = os.path.join("data", "raw", "olivetti_faces.npz")
CSV_PATH = os.path.join("results", "svd_variance.csv")
PLOT_VARIANCE = os.path.join("results", "plots", "fig2_svd_variance_curve.png")
PLOT_EIGENFACES = os.path.join("results", "plots", "fig3_eigenfaces.png")
PLOT_RECON = os.path.join("results", "plots", "fig4_svd_reconstructions.png")

def main():
    """Runs SVD analysis, saves variance metrics, and generates plots for variance curve, eigenfaces, and reconstructions"""
    X, _, _ = load_dataset(DATA_PATH)
    X_centered, mean_face = center_data(X)
    U, s, Vt = compute_svd(X_centered)
    variance_df = compute_variance_table(s)
    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
    if os.path.exists(CSV_PATH):
        os.remove(CSV_PATH)
    variance_df.to_csv(CSV_PATH, index=False)
    eigenfaces = extract_eigenfaces(Vt, n_components=5, image_shape=IMAGE_SHAPE)
    ranks = [5, 20, 50, 100]
    recon_dict = {r: reconstruct_faces(U, s, Vt, mean_face, r) for r in ranks}
    sample_indices = [0, 10, 60, 90]
    plot_svd_variance_curve(variance_df, PLOT_VARIANCE)
    plot_eigenfaces(mean_face, eigenfaces, PLOT_EIGENFACES, image_shape=IMAGE_SHAPE)
    plot_svd_reconstructions(X, recon_dict, sample_indices, PLOT_RECON, image_shape=IMAGE_SHAPE)
    print("SVD Rank Thresholds:")
    for thresh in [0.85, 0.90, 0.95]:
        r_ml = find_rank_for_threshold(variance_df["m_l"].values, thresh)
        r_var = find_rank_for_threshold(variance_df["Variance Explained"].values, thresh)
        print(f"  {int(thresh * 100)}% -> m_l rank: {r_ml:3d} | Variance Explained rank: {r_var:3d}")
    print("\nReconstruction RMSE across all 400 faces:")
    for r in ranks:
        rmse = float(np.sqrt(np.mean((X - recon_dict[r]) ** 2)))
        print(f"  Rank l = {r:3d}: RMSE = {rmse:.4f}")
    print(f"\nSaved metrics : {CSV_PATH}")
    print(f"Saved plots   : {PLOT_VARIANCE}, {PLOT_EIGENFACES}, {PLOT_RECON}")


if __name__ == "__main__":
    main()