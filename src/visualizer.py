import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, OffsetImage

def _save_fig(fig, filepath):
    """Deletes any existing figure file, saves the new figure, and closes it"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    if os.path.exists(filepath):
        os.remove(filepath)
    fig.savefig(filepath, dpi=300, bbox_inches="tight")
    plt.close(fig)

def plot_sample_faces(images, targets, filepath, n_people=10, n_samples=4):
    """Plots a grid of sample faces across multiple individuals"""
    fig, axes = plt.subplots(n_samples, n_people, figsize=(12, 5.2))
    for col in range(n_people):
        person_idx = np.where(targets == col)[0][:n_samples]
        for row, idx in enumerate(person_idx):
            ax = axes[row, col]
            ax.imshow(images[idx], cmap="gray")
            ax.axis("off")
            if row == 0:
                ax.set_title(f"P{col}", fontsize=9)
    fig.suptitle("Sample Olivetti Faces (First 10 Individuals)", fontsize=12)
    fig.tight_layout()
    _save_fig(fig, filepath)

def plot_svd_variance_curve(variance_df, filepath):
    """Plots the singular value spectrum alongside cumulative m_l and squared variance"""
    ranks = variance_df["Rank"].values
    s = variance_df["Singular Value"].values
    m_l = variance_df["m_l"].values
    var_exp = variance_df["Variance Explained"].values
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(ranks, s, linewidth=1.6)
    axes[0].set_xlabel("Rank ($l$)")
    axes[0].set_ylabel("Singular Value ($s_l$)")
    axes[0].set_title("Singular Value Spectrum")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    axes[1].plot(ranks, m_l, label="$m_l$ (sum of $s$)")
    axes[1].plot(ranks, var_exp, linestyle="--", label="Variance explained (sum of $s^2$)")
    axes[1].axhline(0.90, color="red", linestyle=":", linewidth=1.0, label="90% threshold")
    axes[1].set_xlabel("Rank ($l$)")
    axes[1].set_ylabel("Cumulative Fraction")
    axes[1].set_title("Cumulative Variation Captured")
    axes[1].legend(frameon=False)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    fig.tight_layout()
    _save_fig(fig, filepath)

def plot_eigenfaces(mean_face, eigenfaces, filepath, image_shape=(64, 64)):
    """Plots the mean face alongside the first 5 singular vectors (eigenfaces)"""
    n_eig = len(eigenfaces)
    fig, axes = plt.subplots(1, n_eig + 1, figsize=(12, 2.8))
    axes[0].imshow(mean_face.reshape(image_shape), cmap="gray")
    axes[0].set_title("Mean Face", fontsize=10)
    axes[0].axis("off")
    for i in range(n_eig):
        axes[i + 1].imshow(eigenfaces[i], cmap="gray")
        axes[i + 1].set_title(f"Eigenface $v_{i + 1}$", fontsize=10)
        axes[i + 1].axis("off")
    fig.suptitle("Mean Face and First 5 Singular Vectors (Columns of V)", fontsize=12)
    fig.tight_layout()
    _save_fig(fig, filepath)

def plot_svd_reconstructions(original_X, recon_dict, sample_indices, filepath, image_shape=(64, 64)):
    """Plots original faces alongside their low-rank SVD reconstructions"""
    ranks = list(recon_dict.keys())
    n_rows = len(sample_indices)
    n_cols = len(ranks) + 1
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.1 * n_cols, 2.2 * n_rows))
    for r, idx in enumerate(sample_indices):
        axes[r, 0].imshow(original_X[idx].reshape(image_shape), cmap="gray")
        axes[r, 0].axis("off")
        if r == 0:
            axes[r, 0].set_title("Original", fontsize=10)
        for c, rank in enumerate(ranks):
            axes[r, c + 1].imshow(recon_dict[rank][idx].reshape(image_shape), cmap="gray")
            axes[r, c + 1].axis("off")
            if r == 0:
                axes[r, c + 1].set_title(f"Rank l = {rank}", fontsize=10)
    fig.suptitle("Low-Rank SVD Face Reconstructions", fontsize=12)
    fig.tight_layout()
    _save_fig(fig, filepath)

def plot_kmeans_centroids(centroids, filepath, image_shape=(64, 64)):
    """Plots all 40 K-means cluster centroids reshaped as 64x64 average faces"""
    fig, axes = plt.subplots(5, 8, figsize=(11, 7.2))
    for i, ax in enumerate(axes.flat):
        ax.imshow(centroids[i].reshape(image_shape), cmap="gray")
        ax.set_title(f"C{i}", fontsize=8)
        ax.axis("off")
    fig.suptitle("K-means Cluster Centroids (K = 40)", fontsize=12)
    fig.tight_layout()
    _save_fig(fig, filepath)

def plot_kmeans_clusters(images, targets, labels, clean_ids, mixed_ids, filepath, max_cols=6):
    """Plots member faces from representative clean (pure) and mixed K-means clusters"""
    cluster_rows = [("Clean", cid) for cid in clean_ids] + [("Mixed", cid) for cid in mixed_ids]
    n_rows = len(cluster_rows)
    fig, axes = plt.subplots(n_rows, max_cols, figsize=(1.9 * max_cols, 2.1 * n_rows))
    for r, (tag, cid) in enumerate(cluster_rows):
        member_idx = np.where(labels == cid)[0][:max_cols]
        for c in range(max_cols):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(member_idx):
                idx = member_idx[c]
                ax.imshow(images[idx], cmap="gray")
                title = f"{tag} C{cid} | P{targets[idx]}" if c == 0 else f"P{targets[idx]}"
                ax.set_title(title, fontsize=8)
    fig.suptitle("K-means Inspection: Clean (Single-Person) vs. Mixed Clusters", fontsize=12)
    fig.tight_layout()
    _save_fig(fig, filepath)

def plot_tsne_scatter(coords, targets, filepath):
    """Plots the 2D t-SNE embedding colored by person ID with centroid labels"""
    fig, ax = plt.subplots(figsize=(10, 7.5))
    scatter = ax.scatter(coords[:, 0],coords[:, 1],c=targets,cmap="nipy_spectral",s=28,alpha=0.85)
    for person_id in np.unique(targets):
        center = coords[targets == person_id].mean(axis=0)
        ax.text(center[0],center[1],str(person_id),fontsize=7,fontweight="bold",ha="center",va="center",bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.65))
    cbar = fig.colorbar(scatter, ax=ax, pad=0.02)
    cbar.set_label("Person ID (0-39)")
    ax.set_xlabel("t-SNE Dimension 1")
    ax.set_ylabel("t-SNE Dimension 2")
    ax.set_title("Olivetti Faces 2D t-SNE Embedding (Colored by Person ID)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    _save_fig(fig, filepath)

def plot_tsne_archipelago(coords, images, selected_indices, filepath):
    """Plots the 2D t-SNE face-thumbnail archipelago using non-overlapping images"""
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.scatter(coords[:, 0], coords[:, 1], s=10, color="lightgray", alpha=0.5)
    for idx in selected_indices:
        imagebox = OffsetImage(images[idx], cmap="gray", zoom=0.55)
        ab = AnnotationBbox(imagebox, coords[idx], frameon=False, pad=0)
        ax.add_artist(ab)
    x_min, x_max = coords[:, 0].min(), coords[:, 0].max()
    y_min, y_max = coords[:, 1].min(), coords[:, 1].max()
    pad_x = 0.06 * (x_max - x_min)
    pad_y = 0.06 * (y_max - y_min)
    ax.set_xlim(x_min - pad_x, x_max + pad_x)
    ax.set_ylim(y_min - pad_y, y_max + pad_y)
    ax.set_xlabel("t-SNE Dimension 1")
    ax.set_ylabel("t-SNE Dimension 2")
    ax.set_title("Olivetti Faces 2D t-SNE Image Archipelago")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    _save_fig(fig, filepath)