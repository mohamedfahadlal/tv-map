import gzip
import json
import os
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Lock

import requests
from dotenv import load_dotenv
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry

# Load TMDB_API_KEY from .env
load_dotenv()
API_KEY = os.getenv("TMDB_API_KEY")

# Configuration
DATA_DIR = Path("data")
DB_PATH = DATA_DIR / "tmdb_tv.db"
EXPORT_BASE_URL = "http://files.tmdb.org/p/exports"
API_BASE_URL = "https://api.themoviedb.org/3/tv"

# Rate limiting & concurrency (~25 req/s is well within TMDB's ~50 req/s ceiling)
MAX_WORKERS = 8
REQUESTS_PER_SECOND = 25.0


class RateLimiter:
    """Thread-safe rate limiter to cap requests per second."""
    def __init__(self, rate: float):
        self.min_interval = 1.0 / rate
        self.lock = Lock()
        self.last_call = 0.0

    def wait(self):
        with self.lock:
            now = time.monotonic()
            elapsed = now - self.last_call
            if elapsed < self.min_interval:
                time.sleep(self.min_interval - elapsed)
            self.last_call = time.monotonic()


def init_db(db_path: Path) -> sqlite3.Connection:
    """Initialize SQLite database with WAL mode for safe concurrent writes."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS shows (
            id INTEGER PRIMARY KEY,
            name TEXT,
            popularity REAL,
            json_blob TEXT,
            fetched_at TEXT,
            status TEXT
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_status ON shows(status);")
    conn.commit()
    return conn


def download_daily_export() -> Path:
    """Download TMDB's latest daily TV series ID export (tries today, then yesterday UTC)."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    now_utc = datetime.now(timezone.utc)

    for days_back in range(0, 3):
        target_date = now_utc - timedelta(days=days_back)
        date_str = target_date.strftime("%m_%d_%Y")
        filename = f"tv_series_ids_{date_str}.json.gz"
        local_path = DATA_DIR / filename

        if local_path.exists() and local_path.stat().st_size > 0:
            print(f"Using cached export file: {local_path}")
            return local_path

        url = f"{EXPORT_BASE_URL}/{filename}"
        print(f"Checking TMDB export: {url} ...")
        resp = requests.get(url, stream=True, timeout=30)
        if resp.status_code == 200:
            with open(local_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    f.write(chunk)
            print(f"Downloaded {local_path} ({local_path.stat().st_size / 1e6:.1f} MB)")
            return local_path

    raise RuntimeError("Could not download TMDB daily export for the last 3 days.")


def get_top_shows(export_path: Path, top_n: int) -> list[dict]:
    """Parse gzipped JSONL export, sort by popularity descending, and return top N."""
    print(f"Parsing {export_path} and sorting by popularity...")
    shows = []
    with gzip.open(export_path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                shows.append({
                    "id": item["id"],
                    "name": item.get("original_name", ""),
                    "popularity": float(item.get("popularity", 0.0)),
                })
            except (json.JSONDecodeError, KeyError):
                continue

    shows.sort(key=lambda x: x["popularity"], reverse=True)
    return shows[:top_n]


def create_session() -> requests.Session:
    """Create a requests Session supporting both v3 API keys and v4 Bearer tokens."""
    session = requests.Session()
    retries = Retry(
        total=5,
        backoff_factor=1.0,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retries, pool_connections=MAX_WORKERS, pool_maxsize=MAX_WORKERS)
    session.mount("https://", adapter)

    # Support either v4 Read Access Token (JWT) or v3 short API key
    if len(API_KEY) > 40:
        session.headers.update({"Authorization": f"Bearer {API_KEY}"})
    else:
        session.params = {"api_key": API_KEY}

    return session


def fetch_show_details(
    show: dict,
    session: requests.Session,
    limiter: RateLimiter,
) -> tuple[int, str, float, str | None, str]:
    """Fetch full TV show metadata + keywords, aggregate_credits, and content_ratings."""
    show_id = show["id"]
    url = f"{API_BASE_URL}/{show_id}"
    params = {"append_to_response": "keywords,aggregate_credits,content_ratings"}

    limiter.wait()
    try:
        resp = session.get(url, params=params, timeout=15)
        if resp.status_code == 200:
            return (show_id, show["name"], show["popularity"], resp.text, "ok")
        elif resp.status_code == 404:
            return (show_id, show["name"], show["popularity"], None, "not_found")
        else:
            return (show_id, show["name"], show["popularity"], None, f"http_{resp.status_code}")
    except requests.RequestException as exc:
        return (show_id, show["name"], show["popularity"], None, f"error:{type(exc).__name__}")


def run_fetch(top_n: int = 100):
    conn = init_db(DB_PATH)
    export_path = download_daily_export()
    target_shows = get_top_shows(export_path, top_n=top_n)

    # Find already-fetched IDs (skip 'ok' and 'not_found', retry transient errors)
    cur = conn.execute("SELECT id FROM shows WHERE status IN ('ok', 'not_found')")
    existing_ids = {row[0] for row in cur.fetchall()}

    pending_shows = [s for s in target_shows if s["id"] not in existing_ids]
    print(f"Target top {top_n} shows | Already in DB: {len(existing_ids)} | Remaining to fetch: {len(pending_shows)}")

    if not pending_shows:
        print("Nothing left to fetch!")
        return

    session = create_session()
    limiter = RateLimiter(REQUESTS_PER_SECOND)
    batch_buffer = []
    batch_size = 50

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(fetch_show_details, show, session, limiter): show
            for show in pending_shows
        }

        with tqdm(total=len(pending_shows), desc="Fetching TV shows", unit="show") as pbar:
            for future in as_completed(futures):
                show_id, name, popularity, json_blob, status = future.result()
                fetched_at = datetime.now(timezone.utc).isoformat()
                batch_buffer.append((show_id, name, popularity, json_blob, fetched_at, status))

                if len(batch_buffer) >= batch_size:
                    conn.executemany(
                        """
                        INSERT OR REPLACE INTO shows (id, name, popularity, json_blob, fetched_at, status)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        batch_buffer,
                    )
                    conn.commit()
                    batch_buffer.clear()

                pbar.update(1)

    if batch_buffer:
        conn.executemany(
            """
            INSERT OR REPLACE INTO shows (id, name, popularity, json_blob, fetched_at, status)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            batch_buffer,
        )
        conn.commit()

    # Summary stats
    summary = conn.execute("SELECT status, COUNT(*) FROM shows GROUP BY status").fetchall()
    print("\nDatabase Status Summary:")
    for status, count in summary:
        print(f"  {status}: {count}")
    conn.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Fetch top TV shows from TMDB into SQLite.")
    parser.add_argument("--top", type=int, default=100, help="Number of top popular shows to fetch (default: 100)")
    args = parser.parse_args()

    run_fetch(top_n=args.top)