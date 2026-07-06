"""
data_prep.py — Download and prepare the MovieLens 100K dataset.

Steps:
  1. Download ml-100k.zip from GroupLens (free, no signup) into ./data/raw
  2. Parse ratings (u.data) and movie metadata (u.item)
  3. Clean and save tidy CSVs into ./data/processed
  4. Build the full user-item sparse matrix (saved as .npz for reference)
  5. Embed each movie's title + genres with sentence-transformers
     (all-MiniLM-L6-v2, runs locally on CPU) and save the embedding matrix

Everything is indexed consistently: row i of movies.csv == row i of
embeddings.npy == column i of the user-item matrix. train.py relies on this.

Idempotent: skips any step whose output already exists. Use --force to redo.

Usage:
    python data_prep.py [--force]
"""

import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

DATASET_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Genre flag order in u.item (from the dataset's u.genre file).
GENRES = [
    "unknown", "Action", "Adventure", "Animation", "Children's", "Comedy",
    "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror",
    "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
]


def download_dataset() -> Path:
    """Fetch and extract ml-100k.zip. Returns the extracted folder path."""
    extracted = RAW_DIR / "ml-100k"
    if (extracted / "u.data").exists():
        print(f"Dataset already present at {extracted}")
        return extracted

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = RAW_DIR / "ml-100k.zip"
    print(f"Downloading {DATASET_URL} ...")
    try:
        urllib.request.urlretrieve(DATASET_URL, zip_path)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"Download failed ({exc}). Check your internet connection, or "
            f"manually download {DATASET_URL} and extract it into {RAW_DIR}."
        ) from exc

    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(RAW_DIR)
    print(f"Extracted to {extracted}")
    return extracted


def load_and_clean(dataset_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse ratings and movie metadata into tidy DataFrames."""
    ratings = pd.read_csv(
        dataset_dir / "u.data",
        sep="\t",
        names=["user_id", "movie_id", "rating", "timestamp"],
        encoding="latin-1",
    )

    # u.item: movie_id | title | release date | video date | IMDb URL | 19 genre flags
    item_cols = ["movie_id", "title", "release_date", "video_date", "imdb_url"] + GENRES
    movies = pd.read_csv(
        dataset_dir / "u.item",
        sep="|",
        names=item_cols,
        encoding="latin-1",
    )

    # Collapse the 19 one-hot genre flags into a readable pipe-joined string.
    movies["genres"] = movies[GENRES].apply(
        lambda row: "|".join(g for g in GENRES if row[g] == 1 and g != "unknown")
        or "unknown",
        axis=1,
    )
    movies = movies[["movie_id", "title", "genres"]].copy()

    # Basic cleaning: drop ratings pointing at movies missing from metadata,
    # and de-duplicate (keep the latest rating if a user re-rated a movie).
    ratings = ratings[ratings["movie_id"].isin(movies["movie_id"])]
    ratings = (
        ratings.sort_values("timestamp")
        .drop_duplicates(["user_id", "movie_id"], keep="last")
        .reset_index(drop=True)
    )

    # The text each movie gets embedded from: title + genres. (ml-100k has no
    # plot descriptions; title + genres is the available content signal.)
    movies["text"] = movies.apply(
        lambda r: f"{r['title']}. Genres: {r['genres'].replace('|', ', ')}.",
        axis=1,
    )
    movies = movies.sort_values("movie_id").reset_index(drop=True)
    return ratings, movies


def build_user_item_matrix(ratings: pd.DataFrame, movies: pd.DataFrame) -> None:
    """Save the full user-item rating matrix (users x movies, CSR)."""
    out = PROCESSED_DIR / "user_item_matrix.npz"
    user_ids = np.sort(ratings["user_id"].unique())
    u_index = {u: i for i, u in enumerate(user_ids)}
    m_index = {m: i for i, m in enumerate(movies["movie_id"])}

    matrix = sparse.csr_matrix(
        (
            ratings["rating"].astype(np.float32),
            (
                ratings["user_id"].map(u_index),
                ratings["movie_id"].map(m_index),
            ),
        ),
        shape=(len(user_ids), len(movies)),
    )
    sparse.save_npz(out, matrix)
    print(f"User-item matrix {matrix.shape} saved to {out}")


def build_embeddings(movies: pd.DataFrame) -> None:
    """Embed every movie's text locally with all-MiniLM-L6-v2 (CPU is fine)."""
    out = PROCESSED_DIR / "embeddings.npy"
    if out.exists():
        print(f"Embeddings already present at {out}")
        return

    # Imported lazily so the pandas-only steps don't need torch loaded.
    from sentence_transformers import SentenceTransformer

    print(f"Loading embedding model '{EMBEDDING_MODEL}' (downloads ~90MB once)...")
    model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
    embeddings = model.encode(
        movies["text"].tolist(),
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,  # unit vectors -> cosine sim == dot product
    )
    np.save(out, embeddings.astype(np.float32))
    print(f"Embeddings {embeddings.shape} saved to {out}")


def main(force: bool = False) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    ratings_path = PROCESSED_DIR / "ratings.csv"
    movies_path = PROCESSED_DIR / "movies.csv"

    if force:
        for f in PROCESSED_DIR.glob("*"):
            f.unlink()

    dataset_dir = download_dataset()

    if ratings_path.exists() and movies_path.exists():
        print("Processed CSVs already present; loading them.")
        movies = pd.read_csv(movies_path)
        ratings = pd.read_csv(ratings_path)
    else:
        ratings, movies = load_and_clean(dataset_dir)
        ratings.to_csv(ratings_path, index=False)
        movies.to_csv(movies_path, index=False)
        print(
            f"Saved {len(ratings)} ratings from {ratings['user_id'].nunique()} "
            f"users on {len(movies)} movies."
        )

    if not (PROCESSED_DIR / "user_item_matrix.npz").exists():
        build_user_item_matrix(ratings, movies)
    build_embeddings(movies)
    print("Data prep complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Rebuild everything")
    args = parser.parse_args()
    try:
        main(force=args.force)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
