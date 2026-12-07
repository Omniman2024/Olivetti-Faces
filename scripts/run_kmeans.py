import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src import (IMAGE_SHAPE,N_PEOPLE,load_dataset,run_kmeans,summarize_clusters,evaluate_clustering,select_example_clusters,plot_kmeans_centroids,plot_kmeans_clusters)

DATA_PATH = os.path.join("data", "raw", "olivetti_faces.npz")
METRICS_CSV = os.path.join("results", "kmeans_metrics.csv")
SUMMARY_CSV = os.path.join("results", "kmeans_cluster_summary.csv")
PLOT_CENTROIDS = os.path.join("results", "plots", "fig5_kmeans_centroids.png")
PLOT_CLUSTERS = os.path.join("results", "plots", "fig6_kmeans_clusters.png")

def _save_csv(df, filepath):
    """Deletes any existing CSV file and writes the DataFrame"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    if os.path.exists(filepath):
        os.remove(filepath)
    df.to_csv(filepath, index=False)

def main():
    """Runs K-means clustering (K=40), saves metrics/summaries, and generates plots for centroids and example clusters"""
    X, images, targets = load_dataset(DATA_PATH)
    labels, centroids, inertia = run_kmeans(X, n_clusters=N_PEOPLE, random_state=42, n_init=20)
    summary_df = summarize_clusters(targets, labels)
    metrics_df = evaluate_clustering(targets, labels, inertia, summary_df=summary_df)
    clean_ids, mixed_ids = select_example_clusters(summary_df, n_clean=3, n_mixed=3)
    _save_csv(metrics_df, METRICS_CSV)
    _save_csv(summary_df, SUMMARY_CSV)
    plot_kmeans_centroids(centroids, PLOT_CENTROIDS, image_shape=IMAGE_SHAPE)
    plot_kmeans_clusters(images, targets, labels, clean_ids, mixed_ids, PLOT_CLUSTERS)
    print("K-means Clustering Metrics (K = 40):")
    print(metrics_df.to_string(index=False))
    print(f"\nClean example clusters : {clean_ids}")
    print(f"Mixed example clusters : {mixed_ids}")
    print(f"\nSaved metrics : {METRICS_CSV}, {SUMMARY_CSV}")
    print(f"Saved plots   : {PLOT_CENTROIDS}, {PLOT_CLUSTERS}")


if __name__ == "__main__":
    main()