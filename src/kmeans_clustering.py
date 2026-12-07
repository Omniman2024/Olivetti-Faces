import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_rand_score,completeness_score,homogeneity_score,v_measure_score)

def run_kmeans(X, n_clusters=40, random_state=42, n_init=20):
    """Fits K-means clustering and returns cluster labels, centroids, and inertia"""
    model = KMeans(n_clusters=n_clusters,n_init=n_init,random_state=random_state)
    labels = model.fit_predict(X)
    return labels, model.cluster_centers_, float(model.inertia_)

def summarize_clusters(y_true, labels):
    """Builds a per-cluster summary of size, dominant person, purity, and distinct people"""
    rows = []
    for cluster_id in sorted(np.unique(labels)):
        members = y_true[labels == cluster_id]
        unique_people, counts = np.unique(members, return_counts=True)
        dominant_idx = int(np.argmax(counts))
        size = int(len(members))
        dominant_count = int(counts[dominant_idx])
        rows.append({"Cluster": int(cluster_id),"Size": size,"Dominant Person": int(unique_people[dominant_idx]),"Dominant Count": dominant_count,"Purity": dominant_count / size,"Distinct People": int(len(unique_people))})
    return pd.DataFrame(rows)

def evaluate_clustering(y_true, labels, inertia, summary_df=None):
    """Computes overall clustering metrics to evaluate how well K-means separates the 40 people"""
    if summary_df is None:
        summary_df = summarize_clusters(y_true, labels)
    n_clusters = len(summary_df)
    purity = float(summary_df["Dominant Count"].sum() / len(y_true))
    pure_clusters = int((summary_df["Distinct People"] == 1).sum())
    return pd.DataFrame([{"K": n_clusters,"Purity": purity,"ARI": float(adjusted_rand_score(y_true, labels)),"Homogeneity": float(homogeneity_score(y_true, labels)),"Completeness": float(completeness_score(y_true, labels)),"V-Measure": float(v_measure_score(y_true, labels)),"Inertia (L)": inertia,"L * K": inertia * n_clusters,"Pure Clusters": pure_clusters,"Avg Distinct People / Cluster": float(summary_df["Distinct People"].mean())}])

def select_example_clusters(summary_df, n_clean=3, n_mixed=3):
    """Selects representative clean (pure) and mixed clusters for visual inspection"""
    clean = (summary_df.sort_values(by=["Purity", "Size"], ascending=[False, False]).head(n_clean)["Cluster"].tolist())
    mixed = (summary_df.sort_values(by=["Distinct People", "Purity", "Size"],ascending=[False, True, False]).head(n_mixed)["Cluster"].tolist())
    return clean, mixed