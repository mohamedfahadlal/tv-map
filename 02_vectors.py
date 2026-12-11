import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler, normalize

# Paths
DATA_DIR = Path("data")
INPUT_PATH = DATA_DIR / "shows_clean.parquet"
OUTPUT_VECTORS_PATH = DATA_DIR / "vectors.npy"
OUTPUT_META_PATH = DATA_DIR / "vector_features.txt"

# Vocabulary caps
TOP_KEYWORDS = 300
TOP_ACTORS = 100
TOP_CREATORS = 50
TOP_NETWORKS = 30
MIN_PERSON_APPEARANCES = 2  # Only include people appearing in >= 2 shows

# Block weights (tune these based on nearest-neighbor sanity checks)
WEIGHTS = {
    "genres": 2.0,
    "keywords": 1.5,
    "text": 1.5,
    "people": 0.7,
    "networks": 0.8,
    "lang_type": 0.6,
    "numeric": 0.5,
}


def get_top_vocab(series: pd.Series, top_n: int, min_count: int = 1) -> list[str]:
    """Count occurrences across list-columns and return the top N items meeting min_count."""
    counts = Counter()
    for items in series:
        if items is not None:
            # Deduplicate per show so one show doesn't double-count
            counts.update(set(items))
    filtered = [(item, cnt) for item, cnt in counts.most_common() if cnt >= min_count]
    return [item for item, _ in filtered[:top_n]]


def encode_multihot(series: pd.Series, vocab: list[str]) -> tuple[np.ndarray, list[str]]:
    """Multi-hot encode a list-column restricted to a fixed vocabulary."""
    if not vocab:
        return np.zeros((len(series), 0), dtype=np.float32), []
    vocab_set = set(vocab)
    cleaned = [
        [x for x in items if x in vocab_set] if items is not None else []
        for items in series
    ]
    mlb = MultiLabelBinarizer(classes=vocab)
    mat = mlb.fit_transform(cleaned).astype(np.float32)
    return mat, list(mlb.classes_)


def build_numeric_block(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Build log-scaled and standardized numeric features."""
    current_year = pd.Timestamp.now().year

    first_year = df["first_air_year"].fillna(df["first_air_year"].median())
    fallback_last_year = pd.Series(
        np.where(df["status"].isin(["Returning Series", "In Production"]), current_year, first_year),
        index=df.index,
    )
    last_year = df["last_air_year"].fillna(fallback_last_year)
    years_running = (last_year - first_year).clip(lower=0)

    num_df = pd.DataFrame({
        "log_seasons": np.log1p(df["seasons"].clip(lower=0)),
        "log_episodes": np.log1p(df["episodes"].clip(lower=0)),
        "log_years_running": np.log1p(years_running),
        "first_air_year": first_year.astype(float),
        "rating": df["rating"].fillna(df["rating"].median()).astype(float),
        "log_popularity": np.log1p(df["popularity"].clip(lower=0)),
    })

    scaler = StandardScaler()
    scaled = scaler.fit_transform(num_df.values).astype(np.float32)
    return scaled, list(num_df.columns)


def build_text_block(overviews: list[str], model_name: str = "all-MiniLM-L6-v2") -> np.ndarray:
    """Embed show overviews using sentence-transformers."""
    print(f"Encoding {len(overviews):,} overviews with '{model_name}'...")
    model = SentenceTransformer(model_name)
    embeddings = model.encode(
        overviews,
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    return np.asarray(embeddings, dtype=np.float32)


def run_vectorize(skip_text: bool = False, model_name: str = "all-MiniLM-L6-v2"):
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Cleaned dataset not found at {INPUT_PATH}. Run 01b_clean.py first.")

    df = pd.read_parquet(INPUT_PATH)
    n_shows = len(df)
    print(f"Loaded {n_shows:,} clean shows from {INPUT_PATH}")

    if n_shows < 50:
        print(
            f"Warning: Only {n_shows} shows in dataset. People/keyword blocks will be small "
            "until you scale up 01_fetch.py (e.g. --top 5000)."
        )

    blocks = []
    feature_log = []

    def add_block(name: str, matrix: np.ndarray, labels: list[str]):
        if matrix.shape[1] == 0:
            print(f"  [Skip] {name}: 0 features")
            return
        # L2-normalize each row so block dimensionality doesn't bias similarity
        normed = normalize(matrix, norm="l2", axis=1)
        weighted = normed * WEIGHTS[name]
        blocks.append(weighted)
        feature_log.extend([f"{name}:{lbl}" for lbl in labels])
        print(f"  [Added] {name:<10} | dims: {matrix.shape[1]:>3} | weight: {WEIGHTS[name]}")

    print("\nBuilding & normalizing feature blocks:")

    # 1. Genres (all distinct genres present)
    genre_vocab = get_top_vocab(df["genres"], top_n=50, min_count=1)
    genre_mat, genre_labels = encode_multihot(df["genres"], genre_vocab)
    add_block("genres", genre_mat, genre_labels)

    # 2. Top ~300 keywords
    kw_vocab = get_top_vocab(df["keywords"], top_n=TOP_KEYWORDS, min_count=2 if n_shows >= 200 else 1)
    kw_mat, kw_labels = encode_multihot(df["keywords"], kw_vocab)
    add_block("keywords", kw_mat, kw_labels)

    # 3. People: Top ~100 actors + ~50 creators (appearing in multiple shows)
    min_app = MIN_PERSON_APPEARANCES if n_shows >= 100 else 1
    actor_vocab = get_top_vocab(df["cast"], top_n=TOP_ACTORS, min_count=min_app)
    creator_vocab = get_top_vocab(df["creators"], top_n=TOP_CREATORS, min_count=min_app)

    actor_mat, actor_labels = encode_multihot(df["cast"], actor_vocab)
    creator_mat, creator_labels = encode_multihot(df["creators"], creator_vocab)
    people_mat = np.hstack([actor_mat, creator_mat])
    people_labels = [f"actor:{a}" for a in actor_labels] + [f"creator:{c}" for c in creator_labels]
    add_block("people", people_mat, people_labels)

    # 4. Top ~30 networks
    net_vocab = get_top_vocab(df["networks"], top_n=TOP_NETWORKS, min_count=1)
    net_mat, net_labels = encode_multihot(df["networks"], net_vocab)
    add_block("networks", net_mat, net_labels)

    # 5. Original language & show type (one-hot)
    lang_series = df["language"].apply(lambda x: [f"lang:{x}"] if x else [])
    type_series = df["type"].apply(lambda x: [f"type:{x}"] if x else [])
    combined_lt = [l + t for l, t in zip(lang_series, type_series)]
    lt_vocab = get_top_vocab(pd.Series(combined_lt), top_n=50, min_count=1)
    lt_mat, lt_labels = encode_multihot(pd.Series(combined_lt), lt_vocab)
    add_block("lang_type", lt_mat, lt_labels)

    # 6. Numeric block
    num_mat, num_labels = build_numeric_block(df)
    add_block("numeric", num_mat, num_labels)

    # 7. Optional text embedding block (384 dims for all-MiniLM-L6-v2)
    if not skip_text:
        text_mat = build_text_block(df["overview"].tolist(), model_name=model_name)
        text_labels = [f"emb_{i}" for i in range(text_mat.shape[1])]
        add_block("text", text_mat, text_labels)

    # Concatenate all weighted blocks into final float32 matrix
    X = np.hstack(blocks).astype(np.float32)

    # Final row-wise L2 normalization so cosine similarity = dot product
    X = normalize(X, norm="l2", axis=1)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUTPUT_VECTORS_PATH, X)
    OUTPUT_META_PATH.write_text("\n".join(feature_log), encoding="utf-8")

    print(f"\nSaved vector matrix of shape {X.shape} to {OUTPUT_VECTORS_PATH} ({OUTPUT_VECTORS_PATH.stat().st_size / 1e6:.2f} MB)")
    print(f"Saved feature index ({len(feature_log)} columns) to {OUTPUT_META_PATH}")

    # Quick sanity check: top 5 neighbors for the first show in the dataset
    if n_shows > 5:
        sims = X @ X[0]
        top_idx = np.argsort(sims)[::-1][1:6]
        print(f"\nSanity Check — Nearest neighbors to '{df.iloc[0]['name']}':")
        for idx in top_idx:
            print(f"  {sims[idx]:.3f} | {df.iloc[idx]['name']} ({df.iloc[idx]['first_air_year']}) — {', '.join(df.iloc[idx]['genres'])}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build weighted feature vectors for TV shows.")
    parser.add_argument("--skip-text", action="store_true", help="Skip MiniLM overview embeddings for fast testing")
    parser.add_argument("--model", type=str, default="all-MiniLM-L6-v2", help="SentenceTransformer model name")
    args = parser.parse_args()

    run_vectorize(skip_text=args.skip_text, model_name=args.model)