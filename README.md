# Unsupervised Learning on Olivetti Faces: SVD, K-means & t-SNE

A modular Python implementation of **Problem 4.3** from Ryan G. McClarren's *Machine Learning for Engineers* (**Chapter 4: Finding Structure Within a Data Set — Data Reduction and Clustering**).

Without using any identity labels during training, this repository investigates the structure of the **Olivetti Faces** dataset ($400$ grayscale $64 \times 64$ images across $40$ individuals, flattened into a $400 \times 4096$ matrix) by combining **Singular Value Decomposition (SVD)**, **K-means Clustering**, and **t-Distributed Stochastic Neighbor Embedding (t-SNE)**.

---

## Problem Formulation & Methodology

### 1. Singular Value Decomposition
After subtracting the mean face $`\bar{\mathbf{x}}`$ across all $400$ samples, the centered data matrix $`X_{\text{centered}} \in \mathbb{R}^{400 \times 4096}`$ is factored into orthogonal modes ordered by singular value strength:

$$X_{\text{centered}} = U S V^T, \qquad \hat{X}_\ell = \bar{\mathbf{x}} + U_\ell S_\ell V_\ell^T$$

* **Eigenfaces (Columns of $V$):** Reshaping the first $5$ rows of $V^T$ (columns of $V$, each of length $4096$) back into $64 \times 64$ images reveals the dominant orthogonal modes of facial variation.
* **Cumulative Variation:** Evaluates the textbook's linear singular-value fraction $`m_\ell = \frac{\sum_{n=1}^\ell s_n}{\sum_{n=1}^r s_n}`$ alongside standard squared variance explained $`\frac{\sum_{n=1}^\ell s_n^2}{\sum_{n=1}^r s_n^2}`$.

### 2. K-means Clustering
Partitions the $400$ face vectors into $K = 40$ clusters $S_1, \dots, S_{40}$ by minimizing within-cluster squared Euclidean distance to cluster centroids $`\boldsymbol{\mu}_k`$:

$$L = \sum_{k=1}^{K} \sum_{\mathbf{x}_i \in S_k} \Vert{}\mathbf{x}_i - \boldsymbol{\mu}_k\Vert{}^2$$

* **Evaluation:** Uses `n_init=20` random restarts to mitigate local minima and grades unsupervised cluster assignments against true person IDs (`0–39`) using **Purity**, **Adjusted Rand Index (ARI)**, **Homogeneity**, **Completeness**, and **V-Measure**.

### 3. SVD + t-SNE Embedding
Pre-reduces the centered face matrix from $4096$ pixels down to $\ell = 50$ SVD coordinates ($`X_{\text{SVD}} = U_{50} S_{50}`$), then maps points into 2D by minimizing the Kullback–Leibler (KL) divergence between high-dimensional Gaussian neighbor probabilities $p_{ij}$ and low-dimensional Student-$t$ (Cauchy) probabilities $q_{ij}$:

$$L_{\text{KL}} = \sum_{i} \sum_{j} p_{ij} \log \frac{p_{ij}}{q_{ij}}$$

* **Hyperparameters:** Uses `perplexity=15` (matched to the $10$-image-per-person neighborhood size) and `init="pca"` for reproducible 2D embeddings.

---

## Why Three Models? (Pros, Cons & Model Synergy)

No single unsupervised algorithm can compress high-dimensional images, assign discrete identities, and reveal nonlinear manifold geometry simultaneously. Each method addresses a distinct limitation of the others:

| Algorithm | Strengths (Pros) | Limitations (Cons) |
| :--- | :--- | :--- |
| **SVD** | Exact, deterministic matrix factorization; isolates dominant visual modes (eigenfaces) and strips pixel noise ($4096 \to 50$ dims). | Linear only; produces continuous coordinates rather than discrete cluster assignments or a 2D map. |
| **K-means** | Directly tests whether $40$ discrete clusters recover the $40$ individuals; produces interpretable $64 \times 64$ "average face" centroids. | Assumes spherical clusters in raw Euclidean pixel space; sensitive to lighting, glasses, and pose shifts; gives no 2D visualization. |
| **t-SNE** | Preserves local neighborhood structure via heavy-tailed Cauchy probabilities, unfolding tight individual islands and visual gradients in 2D. | Non-parametric (no cluster labels, centroids, or inverse reconstruction); slow and noisy if run directly on $4096$ raw pixels. |

### How the Three Models Connect

```mermaid
flowchart TD
    A["Raw Olivetti Faces<br/>(400 × 4096)"] -->|Mean-Centered| B["SVD (U S Vᵀ)<br/>• Eigenfaces (V₁..₅)<br/>• Rank-ℓ Reconstructions"]
    A -->|Raw Pixels| C["K-means (K = 40)<br/>• 18/40 Pure Clusters<br/>• 60.0% Purity"]
    B -->|"Top ℓ = 50 SVD Coordinates<br/>(400 × 50)"| D["2D t-SNE (perplexity = 15)<br/>• Scatter & Face Archipelago"]
    C -.->|Diagnostic Cross-Check| D
```

* **Direct Pipeline Coupling (`SVD` $\to$ `t-SNE`):** SVD compresses the $4096$-pixel space down to $50$ denoised coordinates before t-SNE runs—accelerating KL optimization and preventing high-frequency pixel noise from distorting neighbor probabilities.
* **Diagnostic Cross-Validation (`SVD` $\leftrightarrow$ `K-means` $\leftrightarrow$ `t-SNE`):** SVD's top eigenfaces expose that pixel variance is dominated by lighting and glasses rather than pure identity. That directly explains why K-means mixes people with similar lighting (`60.0%` purity), while t-SNE's local neighborhood mapping confirms that individuals with strong visual anchors separate cleanly while neutral frontal faces overlap in the center.

---

## Repository Structure & Execution Pipeline

```text
olivetti-faces/
├── data/
│   └── raw/
│       ├── .gitkeep
│       └── olivetti_faces.npz             # Frozen 400x4096 dataset (auto-generated, gitignored)
├── results/
│   ├── svd_variance.csv                   # Singular values, m_l & squared variance
│   ├── kmeans_metrics.csv                 # Overall K=40 clustering evaluation metrics
│   ├── kmeans_cluster_summary.csv         # Per-cluster size, dominant person & purity
│   └── plots/
│       ├── fig1_sample_faces.png          # Grid of sample faces across first 10 individuals
│       ├── fig2_svd_variance_curve.png    # Singular value spectrum & cumulative variance curves
│       ├── fig3_eigenfaces.png            # Mean face + first 5 right singular vectors (V)
│       ├── fig4_svd_reconstructions.png   # Original vs. low-rank SVD reconstructions
│       ├── fig5_kmeans_centroids.png      # All 40 learned K-means centroid faces
│       ├── fig6_kmeans_clusters.png       # Clean (single-person) vs. mixed K-means clusters
│       ├── fig7_tsne_scatter.png          # 2D t-SNE embedding colored by person ID
│       └── fig8_tsne_archipelago.png      # 2D t-SNE face-thumbnail archipelago
├── scripts/
│   ├── prepare_data.py                    # Step 1: Fetch/freeze dataset + generate Fig. 1
│   ├── run_svd.py                         # Step 2: SVD + eigenfaces + generate Figs. 2–4
│   ├── run_kmeans.py                      # Step 3: K-means (K=40) + generate Figs. 5–6
│   └── run_tsne.py                        # Step 4: SVD + 2D t-SNE + generate Figs. 7–8
├── src/
│   ├── __init__.py                        # Package exports
│   ├── data_loader.py                     # Dataset fetching, .npz caching & mean-centering
│   ├── svd_analysis.py                    # Compact SVD, m_l, eigenfaces & projection
│   ├── kmeans_clustering.py               # K-means fitting, purity/ARI & cluster inspection
│   ├── tsne_embedding.py                  # 2D t-SNE embedding & non-overlapping thumbnail filter
│   └── visualizer.py                      # Pure-Matplotlib plotting suite (Figs. 1–8)
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Results and Discussion

### 1. Dataset Overview (`prepare_data.py`)

![Sample Olivetti Faces](results/plots/fig1_sample_faces.png)
*Fig-1: Sample grid of the first 10 individuals (`P0`–`P9`), showing within-person variations in head tilt, facial expression, lighting, and glasses that challenge pixel-level clustering.*

---

### 2. Singular Value Decomposition & Eigenfaces (`run_svd.py`)

**A. Rank Thresholds for Cumulative Variation**

| Target Threshold | Textbook Metric $`m_\ell`$ ($`\sum s_n`$) | Squared Variance Explained ($`\sum s_n^2`$) | Compression Ratio (vs. $4096$ pixels) |
| :---: | :---: | :---: | :---: |
| **85%** | Rank `223` | Rank `40` | `102.4×` (at Rank 40) |
| **90%** | Rank `266` | Rank `66` | `62.1×` (at Rank 66) |
| **95%** | Rank `320` | Rank `123` | `33.3×` (at Rank 123) |

**B. Low-Rank Reconstruction Error Across All 400 Faces**

| Reconstruction Rank ($\ell$) | Retained Dimensions | Reconstruction RMSE | Visual Fidelity |
| :---: | :---: | :---: | :--- |
| **5** | $5 / 4096$ | `0.0938` | Generic blurred face; captures coarse lighting and head outline only |
| **20** | $20 / 4096$ | `0.0675` | Glasses frames, hairline, and rough facial proportions emerge |
| **50** | $50 / 4096$ | `0.0493` | Individual identity, eye shape, and expressions are clearly recognizable |
| **100** | $100 / 4096$ | `0.0353` | Sharp facial detail closely matching original $64 \times 64$ images |

![SVD Variance Curve](results/plots/fig2_svd_variance_curve.png)
*Fig-2: Left: Steep drop in singular values showing that most facial energy concentrates in the leading modes. Right: 66 modes capture 90% of squared variance, whereas linear* $`m_\ell`$ *requires 266 modes due to the long tail of fine pixel details.*

![Mean Face and Top 5 Eigenfaces](results/plots/fig3_eigenfaces.png)
*Fig-3: Mean face alongside the first five columns of $V$ reshaped to $64 \times 64$:* $`v_1`$ *captures overall illumination/skin-tone contrast,* $`v_2`$ *captures left-to-right shadow direction, and* $`v_3`$–$`v_5`$ *encode glasses, facial hair, and smiling expressions.*

![Low-Rank SVD Reconstructions](results/plots/fig4_svd_reconstructions.png)
*Fig-4: Original faces compared against rank-5, rank-20, rank-50, and rank-100 SVD approximations, illustrating how 50 modes (~1.2% of original pixel count) already restore distinct personal features.*

---

### 3. K-means Clustering with $K = 40$ (`run_kmeans.py`)

**A. Overall Clustering Performance (`K = 40`, `n_init = 20`)**

| Metric | Value | Interpretation |
| :--- | :---: | :--- |
| **Purity** | `0.6000` (`60.0%`) | 240 of 400 faces match their cluster's dominant individual |
| **Adjusted Rand Index (ARI)** | `0.3879` | Moderate agreement above random chance (`0.0`) |
| **Homogeneity** | `0.7404` | Most clusters contain faces from a single dominant person |
| **Completeness** | `0.7659` | Most photos of a given person land in the same cluster |
| **V-Measure** | `0.7529` | Harmonic mean balancing cluster homogeneity and completeness |
| **Inertia ($L$)** | `12062.91` | Total within-cluster squared Euclidean distance across $40$ centroids |
| **$L \cdot K$** | `482516.38` | Loss scaled by cluster count ($K = 40$) for model-selection comparison |
| **Pure Clusters** | `18 / 40` | Fewer than half of the clusters isolate a single individual cleanly |
| **Avg People per Cluster** | `2.9` | Average number of distinct individuals grouped into each cluster |

**B. Representative Clean vs. Mixed Clusters**

| Category | Cluster ID | Members Included (True Person IDs) | Visual Driver |
| :--- | :---: | :--- | :--- |
| **Clean (100% Pure)** | `C4` | `P33` only | Heavy glasses and distinctive facial contours anchor every photo |
| **Clean (100% Pure)** | `C7` | `P32` only | Consistent dark hair framing and frontal lighting across shots |
| **Clean (100% Pure)** | `C8` | `P10` only | High-contrast eyebrows and mustache dominate Euclidean pixel distance |
| **Mixed (Failure)** | `C0` | `P3`, `P4` | Smooth frontal faces under similar bright lighting merge together |
| **Mixed (Failure)** | `C28` | `P4`, `P8`, `P9`, `P12` | Similar neutral expressions and mid-tone illumination blur identities |
| **Mixed (Failure)** | `C9` | `P0`, `P3`, `P4`, `P9` | Overexposed/bright frontal lighting overrides subtle facial geometry |

![K-means Cluster Centroids](results/plots/fig5_kmeans_centroids.png)
*Fig-5: All 40 learned K-means centroids reshaped to $64 \times 64$: sharp centroids (`C4`, `C6`, `C7`, `C8`, `C11`) correspond to pure single-person clusters, while blurry centroids (`C0`, `C9`, `C28`) are averages across multiple mixed individuals.*

![K-means Clean vs Mixed Inspection](results/plots/fig6_kmeans_clusters.png)
*Fig-6: Each row displays up to 6 members assigned to one K-means cluster, labeled with their true person ID (`P#`): the top 3 rows (`C4`, `C7`, `C8`) isolate single individuals cleanly, whereas the bottom 3 rows (`C0`, `C28`, `C9`) group different people sharing similar brightness and pose.*

---

### 4. 2D t-SNE Embedding & Face Archipelago (`run_tsne.py`)

* **Pipeline Summary:** Reduced $400 \times 4096 \to 400 \times 50$ via SVD (`87.2%` squared variance retained), embedded to $400 \times 2$ with t-SNE (`perplexity=15`), and rendered $56 / 400$ non-overlapping thumbnails (`min_dist_fraction=0.055`).

![2D t-SNE Scatter Plot](results/plots/fig7_tsne_scatter.png)
*Fig-7: 2D t-SNE embedding colored and labeled by true Person ID (`0`–`39`): outer islands (`1`, `10`, `13`, `21`, `26`, `31`, `32`, `33`, `38`) isolate individuals far more cleanly than K-means, while split labels (`28`, `35`, `36`) reveal individuals divided into two sub-clusters due to glasses or head-turn changes.*

![2D t-SNE Face Archipelago](results/plots/fig8_tsne_archipelago.png)
*Fig-8: 2D t-SNE archipelago displaying 56 non-overlapping $64 \times 64$ face thumbnails over the full 400-point gray layout, revealing global organization by contrast and facial hair on the right, glasses along the bottom, and bright frontal faces near the center.*

---

## Key Takeaways

1. **Pixel Variance Is Not Identity (SVD):** The top singular vectors of raw face images capture **illumination intensity and shadow direction** ($`v_1, v_2`$) before individual facial geometry, while 50–66 modes suffice to compress the $4096$-pixel images with minimal reconstruction loss (`RMSE = 0.0493` at rank 50).
2. **Why K-means Only Finds 18/40 Pure Clusters:** Because K-means partitions space using unweighted Euclidean distance across all $4096$ pixels, individuals with strong visual anchors (glasses, mustache, distinct framing) form pure clusters (`60.0%` overall purity), whereas people with similar frontal lighting collapse into mixed buckets.
3. **Local Neighborhoods Outperform Global Centroids (t-SNE):** By operating on $50$ denoised SVD coordinates and preserving local neighbor probabilities, t-SNE separates many more individuals into distinct islands than K-means—while visually exposing why some people split into two sub-clusters (putting glasses on/off or turning their head).

---

## How to Run This Project

### 1. Clone the Repository
```bash
git clone [https://github.com/Omniman2024/olivetti-faces.git](https://github.com/Omniman2024/olivetti-faces.git)
cd olivetti-faces
```
### 2. Run the Full Pipeline
Execute the four sequential scripts from the project root to download/freeze the dataset, generate all CSV metrics, and reproduce **Figs. 1–8**:
```bash
python scripts/prepare_data.py && python scripts/run_svd.py && python scripts/run_kmeans.py && python scripts/run_tsne.py
```