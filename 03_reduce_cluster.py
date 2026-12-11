import argparse
import colorsys
from pathlib import Path

import hdbscan
import numpy as np
import pandas as pd
import umap
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

# Paths
DATA_DIR = Path("data")
SHOWS_PATH = DATA_DIR / "shows_clean.parquet"
VECTORS_PATH = DATA_DIR / "vectors.npy"
OUTPUT_PATH = DATA_DIR / "shows_clustered.parquet"

# Default Hyperparameters
RANDOM_STATE = 42
N_NEIGHBORS_2D = 20
MIN_DIST_2D = 0.15
CLUSTER_DIMS = 30
DEFAULT_MIN_CLUSTER_SIZE = 35
TOP_K_NEIGHBORS = 20


def generate_cluster_palette(n_clusters: int) -> dict[int, np.ndarray]:
    """Generate distinct RGB colors (0-255 float) for each cluster ID using golden-angle spacing."""
    palette = {}
    golden_ratio_conjugate = 0.618033988749895
    hue = 0.12  # Starting hue

    for cluster_id in range(n_clusters):
        hue = (hue + golden_ratio_conjugate) % 1.0
        # Vary saturation and lightness slightly across clusters for visual richness
        saturation = 0.72 + (cluster_id % 3) * 0.06  # 0.72 - 0.84
        lightness = 0.54 + ((cluster_id // 3) % 2) * 0.06  # 0.54 or 0.60
        r, g, b = colorsys.hls_to_rgb(hue, lightness, saturation)
        palette[cluster_id] = np.array([r * 255.0, g * 255.0, b * 255.0], dtype=np.float32)

    return palette


def rgb_to_hex(rgb: np.ndarray) -> str:
    """Convert a 3-element RGB array (0-255) to a #RRGGBB hex string."""
    r, g, b = np.clip(np.round(rgb), 0, 255).astype(int)
    return f"#{r:02x}{g:02x}{b:02x}"


def compute_blended_colors(
    labels: np.ndarray,
    probs: np.ndarray,
    nn_indices: np.ndarray,
    nn_distances: np.ndarray,
) -> list[str]:
    """
    Assign crisp cluster colors to core members and blend nearest-cluster RGB colors
    for noise points (-1) and low-confidence edge points so transitions look continuous.
    """
    unique_clusters = sorted([c for c in set(labels) if c >= 0])
    n_clusters = len(unique_clusters)
    n_shows = len(labels)

    if n_clusters == 0:
        # Fallback if HDBSCAN finds 0 clusters on a tiny test set
        return ["#6c8ebf"] * n_shows

    # Map raw cluster IDs to 0..K-1 in case any ID is non-contiguous
    id_to_idx = {cid: idx for idx, cid in enumerate(unique_clusters)}
    palette = generate_cluster_palette(n_clusters)
    neutral_fallback = np.array([140.0, 148.0, 160.0], dtype=np.float32)

    hex_colors = []
    for i in range(n_shows):
        cid = labels[i]
        prob = probs[i]

        # Pure cluster color for confident cluster members
        if cid >= 0 and prob >= 0.5:
            rgb = palette[id_to_idx[cid]]
            hex_colors.append(rgb_to_hex(rgb))
            continue

        # Blend colors of nearest neighbors that belong to valid clusters
        neighbor_idxs = nn_indices[i]
        neighbor_dists = nn_distances[i]

        weighted_rgb = np.zeros(3, dtype=np.float32)
        total_weight = 0.0

        for n_idx, dist in zip(neighbor_idxs, neighbor_dists):
            n_cid = labels[n_idx]
            if n_cid >= 0:
                # Cosine similarity in [0, 1], squared to emphasize closest cluster edges
                sim = max(1.0 - float(dist), 0.01)
                weight = sim ** 2
                weighted_rgb += palette[id_to_idx[n_cid]] * weight
                total_weight += weight

        if total_weight > 0:
            blended_rgb = weighted_rgb / total_weight
            # If this is a low-confidence member of a real cluster, mix 50/50 with its own cluster color
            if cid >= 0:
                own_rgb = palette[id_to_idx[cid]]
                blended_rgb = 0.5 * own_rgb + 0.5 * blended_rgb
        else:
            blended_rgb = palette[id_to_idx[cid]] if cid >= 0 else neutral_fallback

        hex_colors.append(rgb_to_hex(blended_rgb))

    return hex_colors


def run_reduce_and_cluster(
    min_cluster_size: int = DEFAULT_MIN_CLUSTER_SIZE,
    n_neighbors: int = N_NEIGHBORS_2D,
    min_dist: float = MIN_DIST_2D,
    use_pca_prefilter: bool = False,
):
    if not SHOWS_PATH.exists() or not VECTORS_PATH.exists():
        raise FileNotFoundError("Missing shows_clean.parquet or vectors.npy. Run Stages 2 and 3 first.")

    df = pd.read_parquet(SHOWS_PATH)
    X = np.load(VECTORS_PATH)
    n_shows, n_dims = X.shape

    if len(df) != n_shows:
        raise ValueError(f"Row mismatch: {len(df)} shows in Parquet vs {n_shows} rows in vectors.npy")

    print(f"Loaded {n_shows:,} shows with {n_dims}-dimensional vectors.")

    # Optional PCA pre-reduction (mostly useful when scaling to 30k+ shows)
    X_umap_input = X
    if use_pca_prefilter and n_dims > 50 and n_shows > 60:
        print("Running PCA to 50 dimensions prior to UMAP...")
        pca = PCA(n_components=50, random_state=RANDOM_STATE)
        X_umap_input = pca.fit_transform(X)

    # ---------------------------------------------------------
    # A. 2D Map Coordinates (UMAP with cosine metric)
    # ---------------------------------------------------------
    safe_neighbors_2d = min(n_neighbors, max(2, n_shows - 1))
    print(f"\n[A] Computing 2D UMAP projection (n_neighbors={safe_neighbors_2d}, min_dist={min_dist})...")
    reducer_2d = umap.UMAP(
        n_components=2,
        metric="cosine",
        n_neighbors=safe_neighbors_2d,
        min_dist=min_dist,
        random_state=RANDOM_STATE,
    )
    coords_2d = reducer_2d.fit_transform(X_umap_input)

    # Normalize x and y cleanly into [0, 1] range for canvas rendering
    x_min, x_max = coords_2d[:, 0].min(), coords_2d[:, 0].max()
    y_min, y_max = coords_2d[:, 1].min(), coords_2d[:, 1].max()
    df["x"] = ((coords_2d[:, 0] - x_min) / max(x_max - x_min, 1e-8)).round(5)
    df["y"] = ((coords_2d[:, 1] - y_min) / max(y_max - y_min, 1e-8)).round(5)

    # ---------------------------------------------------------
    # B. Clustering (30D UMAP -> HDBSCAN)
    # ---------------------------------------------------------
    cluster_dims = min(CLUSTER_DIMS, n_dims - 1, max(2, n_shows - 2))
    safe_neighbors_cl = min(30, max(2, n_shows - 1))
    print(f"[B] Reducing to {cluster_dims}D UMAP (min_dist=0.0) for HDBSCAN clustering...")
    reducer_cluster = umap.UMAP(
        n_components=cluster_dims,
        metric="cosine",
        n_neighbors=safe_neighbors_cl,
        min_dist=0.0,
        random_state=RANDOM_STATE,
    )
    X_cluster = reducer_cluster.fit_transform(X)

    effective_min_cluster = min(min_cluster_size, max(5, n_shows // 15))
    print(f"    Running HDBSCAN (min_cluster_size={effective_min_cluster})...")
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=effective_min_cluster,
        min_samples=max(5, effective_min_cluster // 3),
        metric="euclidean",
        cluster_selection_method="eom",
    )
    labels = clusterer.fit_predict(X_cluster)
    probs = clusterer.probabilities_

    df["cluster"] = labels.astype(int)
    df["cluster_prob"] = probs.round(4)

    n_clusters = len([c for c in set(labels) if c >= 0])
    n_noise = int((labels == -1).sum())
    print(f"    Found {n_clusters} clusters | Noise points (-1): {n_noise:,} ({n_noise / n_shows:.1%})")

    # ---------------------------------------------------------
    # C. Nearest Neighbors on Full Vectors (Cosine)
    # ---------------------------------------------------------
    k = min(TOP_K_NEIGHBORS + 1, n_shows)
    print(f"[C] Computing top {k - 1} exact nearest neighbors on full {n_dims}D vectors...")
    nn = NearestNeighbors(n_neighbors=k, metric="cosine", n_jobs=-1)
    nn.fit(X)
    distances, indices = nn.kneighbors(X)

    # Exclude index 0 (the show itself)
    nn_indices = indices[:, 1:]
    nn_distances = distances[:, 1:]

    show_ids = df["id"].to_numpy()
    df["neighbors"] = [show_ids[row].tolist() for row in nn_indices]

    # ---------------------------------------------------------
    # D. Continuous Cluster & Edge Color Blending
    # ---------------------------------------------------------
    print("[D] Assigning cluster hues and blending colors for noise/boundary shows...")
    df["color"] = compute_blended_colors(labels, probs, nn_indices, nn_distances)

    # Save enriched dataset for Stage 5 (points.json export)
    df.to_parquet(OUTPUT_PATH, index=False)
    print(f"\nSaved clustered dataset to {OUTPUT_PATH} ({OUTPUT_PATH.stat().st_size / 1e6:.2f} MB)")

    # Print quick cluster summary (top shows per cluster)
    if n_clusters > 0:
        print("\nCluster Preview (Top 3 most popular shows per cluster):")
        for cid in sorted([c for c in set(labels) if c >= 0])[:15]:
            sub = df[df["cluster"] == cid]
            top_names = ", ".join(sub["name"].head(3).tolist())
            top_genres = pd.Series([g for gs in sub["genres"] for g in gs]).value_counts().head(2).index.tolist()
            print(f"  Cluster {cid:>2} ({len(sub):>3} shows) [{'/'.join(top_genres)}]: {top_names}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Project vectors to 2D, cluster with HDBSCAN, and blend colors.")
    parser.add_argument("--min-cluster-size", type=int, default=DEFAULT_MIN_CLUSTER_SIZE, help="HDBSCAN min_cluster_size (default: 35)")
    parser.add_argument("--n-neighbors", type=int, default=N_NEIGHBORS_2D, help="UMAP 2D n_neighbors (default: 20)")
    parser.add_argument("--min-dist", type=float, default=MIN_DIST_2D, help="UMAP 2D min_dist (default: 0.15)")
    parser.add_argument("--pca", action="store_true", help="Pre-reduce to 50D with PCA before 2D UMAP")
    args = parser.parse_args()

    run_reduce_and_cluster(
        min_cluster_size=args.min_cluster_size,
        n_neighbors=args.n_neighbors,
        min_dist=args.min_dist,
        use_pca_prefilter=args.pca,
    )