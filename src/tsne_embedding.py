import numpy as np
from sklearn.manifold import TSNE

def compute_tsne(X_input,n_components=2,perplexity=15,learning_rate="auto",random_state=42):
    """Computes a 2D t-SNE embedding from the input feature matrix"""
    model = TSNE(n_components=n_components,perplexity=perplexity,learning_rate=learning_rate,init="pca",random_state=random_state)
    return model.fit_transform(X_input)

def select_non_overlapping_indices(coords, min_dist_fraction=0.055):
    """Greedily selects well-spaced point indices to prevent thumbnail overlap"""
    coord_span = float(np.max(np.ptp(coords, axis=0)))
    min_dist = min_dist_fraction * coord_span
    selected_idx = []
    selected_coords = []
    for i, pt in enumerate(coords):
        if not selected_coords:
            selected_idx.append(i)
            selected_coords.append(pt)
        else:
            dists = np.linalg.norm(np.array(selected_coords) - pt, axis=1)
            if np.min(dists) >= min_dist:
                selected_idx.append(i)
                selected_coords.append(pt)
    return selected_idx