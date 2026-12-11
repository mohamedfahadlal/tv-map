import json
import sqlite3
from pathlib import Path

import pandas as pd
from tqdm import tqdm

# Configuration
DATA_DIR = Path("data")
DB_PATH = DATA_DIR / "tmdb_tv.db"
OUTPUT_PATH = DATA_DIR / "shows_clean.parquet"

# Filtering rules
MIN_VOTES = 20
EXCLUDED_TYPES = {"News", "Talk Show", "Video", "Reality"}
EXCLUDED_GENRES = {"News", "Talk", "Soap"}
TOP_CAST_LIMIT = 8
EXCLUDED_KEYWORDS = {"pro wrestling", "wrestling", "professional wrestling", "music program"}

def parse_year(date_str: str | None) -> int | None:
    """Safely extract 4-digit year from YYYY-MM-DD."""
    if not date_str or len(date_str) < 4:
        return None
    try:
        return int(date_str[:4])
    except ValueError:
        return None


def extract_show_record(row_id: int, blob_str: str) -> dict | None:
    """Parse raw TMDB JSON blob, apply filters, and extract clean fields."""
    try:
        data = json.loads(blob_str)
    except json.JSONDecodeError:
        return None

    # 1. Basic quality & junk filters
    vote_count = data.get("vote_count") or 0
    if vote_count < MIN_VOTES:
        return None

    overview = (data.get("overview") or "").strip()
    if not overview:
        return None

    show_type = (data.get("type") or "").strip()
    if show_type in EXCLUDED_TYPES:
        return None
    
    genres = [g["name"] for g in data.get("genres", []) if g.get("name")]
    if not genres or any(g in EXCLUDED_GENRES for g in genres):
        return None

    # 2. Extract keywords (note: TMDB TV endpoint uses 'results', not 'keywords')
    kw_list = data.get("keywords", {}).get("results", [])
    keywords = [k["name"].lower().strip() for k in kw_list if k.get("name")]

    if any(k in EXCLUDED_KEYWORDS for k in keywords):
        return None
    
    # 3. Extract top cast sorted by total_episode_count descending
    raw_cast = data.get("aggregate_credits", {}).get("cast", [])
    sorted_cast = sorted(
        raw_cast,
        key=lambda c: c.get("total_episode_count", 0),
        reverse=True,
    )
    top_cast = [c["name"] for c in sorted_cast[:TOP_CAST_LIMIT] if c.get("name")]

    # 4. Extract creators & networks
    creators = [c["name"] for c in data.get("created_by", []) if c.get("name")]
    networks = [n["name"] for n in data.get("networks", []) if n.get("name")]

    # 5. Temporal & structural fields
    first_air_year = parse_year(data.get("first_air_date"))
    last_air_year = parse_year(data.get("last_air_date"))

    # Origin country (list of ISO codes, e.g. ['US'])
    origin_countries = data.get("origin_country") or []

    return {
        "id": row_id,
        "name": data.get("name") or data.get("original_name") or "",
        "original_name": data.get("original_name") or "",
        "genres": genres,
        "keywords": keywords,
        "cast": top_cast,
        "creators": creators,
        "networks": networks,
        "seasons": int(data.get("number_of_seasons") or 0),
        "episodes": int(data.get("number_of_episodes") or 0),
        "first_air_year": first_air_year,
        "last_air_year": last_air_year,
        "status": data.get("status") or "",
        "type": show_type,
        "language": data.get("original_language") or "",
        "origin_country": origin_countries,
        "rating": float(data.get("vote_average") or 0.0),
        "vote_count": int(vote_count),
        "popularity": float(data.get("popularity") or 0.0),
        "overview": overview,
    }


def run_clean():
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Database not found at {DB_PATH}. Run 01_fetch.py first.")

    conn = sqlite3.connect(DB_PATH)
    total_rows = conn.execute("SELECT COUNT(*) FROM shows WHERE status = 'ok'").fetchone()[0]
    print(f"Loaded {total_rows:,} raw 'ok' shows from {DB_PATH}")

    cursor = conn.execute("SELECT id, json_blob FROM shows WHERE status = 'ok'")
    records = []

    for row_id, blob_str in tqdm(cursor, total=total_rows, desc="Cleaning & filtering", unit="show"):
        if not blob_str:
            continue
        cleaned = extract_show_record(row_id, blob_str)
        if cleaned is not None:
            records.append(cleaned)

    conn.close()

    df = pd.DataFrame(records)
    df = df.sort_values(by="popularity", ascending=False).reset_index(drop=True)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUTPUT_PATH, index=False)

    print(f"\nSaved {len(df):,} clean shows to {OUTPUT_PATH} ({OUTPUT_PATH.stat().st_size / 1e6:.2f} MB)")
    print(f"Dropped {total_rows - len(df):,} low-vote, missing-overview, or non-scripted shows.")
    print("\nTop 5 Shows in Clean Dataset:")
    print(df[["id", "name", "type", "first_air_year", "rating", "vote_count"]].head(5).to_string(index=False))
    print("\nShow Type Breakdown:")
    print(df["type"].value_counts().to_string())


if __name__ == "__main__":
    run_clean()