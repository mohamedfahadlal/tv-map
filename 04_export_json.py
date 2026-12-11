import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

# Paths
DATA_DIR = Path("data")
INPUT_PATH = DATA_DIR / "shows_clustered.parquet"
OUTPUT_PATH = DATA_DIR / "points.json"

DEFAULT_MAX_OVERVIEW = 220


def truncate_text(text: str, max_len: int) -> str:
    """Truncate text cleanly at a word boundary without cutting words in half."""
    if not text:
        return ""
    text = " ".join(text.split())  # Normalize whitespace/newlines
    if max_len <= 0 or len(text) <= max_len:
        return text
    cut = text[:max_len].rsplit(" ", 1)[0]
    return (cut if len(cut) > max_len * 0.6 else text[:max_len]).rstrip(".,;:") + "…"


def build_vocab_index(series: pd.Series) -> tuple[list[str], dict[str, int]]:
    """Build a sorted lookup list of unique strings and a string -> index mapping."""
    counts = Counter()
    for items in series:
        if items is not None:
            counts.update(items)
    vocab = [item for item, _ in counts.most_common()]
    return vocab, {item: idx for idx, item in enumerate(vocab)}


def export_points_json(max_overview: int = DEFAULT_MAX_OVERVIEW):
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Clustered dataset not found at {INPUT_PATH}. Run 03_reduce_cluster.py first.")

    df = pd.read_parquet(INPUT_PATH)
    n_shows = len(df)
    print(f"Loaded {n_shows:,} clustered shows from {INPUT_PATH}")

    # Ensure x and y are strictly normalized to [0, 1]
    x_min, x_max = float(df["x"].min()), float(df["x"].max())
    y_min, y_max = float(df["y"].min()), float(df["y"].max())
    x_norm = ((df["x"] - x_min) / max(x_max - x_min, 1e-8)).round(4)
    y_norm = ((df["y"] - y_min) / max(y_max - y_min, 1e-8)).round(4)

    # Build lookup tables for genres and networks to avoid repeating strings
    genre_list, genre_to_id = build_vocab_index(df["genres"])
    network_list, network_to_id = build_vocab_index(df["networks"])

    # Precompute cluster centroids & auto-labels for Stage 6 map labels
    clusters_meta = {}
    valid_cids = sorted([int(c) for c in df["cluster"].unique() if c >= 0])
    for cid in valid_cids:
        sub = df[df["cluster"] == cid]
        sub_x = x_norm.loc[sub.index]
        sub_y = y_norm.loc[sub.index]

        # Top 2 genres in this cluster for automatic label suggestion
        g_counts = Counter(g for gs in sub["genres"] if gs is not None for g in gs)
        top_genres = [g for g, _ in g_counts.most_common(2)]
        label = " / ".join(top_genres) if top_genres else f"Cluster {cid}"

        # Representative color (median/mode color of confident members)
        rep_color = sub["color"].mode().iloc[0] if not sub["color"].empty else "#888888"

        clusters_meta[str(cid)] = {
            "label": label,
            "x": round(float(sub_x.median()), 4),
            "y": round(float(sub_y.median()), 4),
            "count": int(len(sub)),
            "color": rep_color,
        }

    # Build compact per-show records
    points = []
    for idx, row in df.iterrows():
        yr_val = row["first_air_year"]
        year = int(yr_val) if pd.notna(yr_val) else None

        genres_idx = [genre_to_id[g] for g in (row["genres"] if row["genres"] is not None else []) if g in genre_to_id]
        networks_idx = [network_to_id[nw] for nw in (row["networks"] if row["networks"] is not None else []) if nw in network_to_id]
        neighbors = [int(nid) for nid in (row["neighbors"] if row["neighbors"] is not None else [])][:20]

        points.append({
            "i": int(row["id"]),
            "n": str(row["name"]),
            "x": float(x_norm.iloc[idx]),
            "y": float(y_norm.iloc[idx]),
            "c": int(row["cluster"]),
            "h": str(row["color"]),
            "yr": year,
            "r": round(float(row["rating"]), 1),
            "g": genres_idx,
            "nw": networks_idx,
            "o": truncate_text(str(row["overview"]), max_overview),
            "nb": neighbors,
        })

    payload = {
        "meta": {
            "count": len(points),
            "keys": {
                "i": "id",
                "n": "name",
                "x": "x (0-1)",
                "y": "y (0-1)",
                "c": "cluster (-1=noise)",
                "h": "hex color",
                "yr": "first_air_year",
                "r": "rating",
                "g": "genre indices",
                "nw": "network indices",
                "o": "overview",
                "nb": "20 neighbor ids",
            },
        },
        "genres": genre_list,
        "networks": network_list,
        "clusters": clusters_meta,
        "points": points,
    }

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"), ensure_ascii=False)

    size_mb = OUTPUT_PATH.stat().st_size / 1e6
    print(f"Exported {len(points):,} shows to {OUTPUT_PATH} ({size_mb:.2f} MB)")
    print(f"Included {len(genre_list)} genres, {len(network_list)} networks, and {len(clusters_meta)} cluster centroids.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export compact points.json for the interactive canvas frontend.")
    parser.add_argument(
        "--max-overview",
        type=int,
        default=DEFAULT_MAX_OVERVIEW,
        help="Max character length for show overviews (0 = full text, default: 220)",
    )
    args = parser.parse_args()

    export_points_json(max_overview=args.max_overview)