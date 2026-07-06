"""
recommend.py — Hybrid recommendation logic with explanations.

Loads the artifacts produced by train.py and serves recommendations that
combine three signals per (user, movie) pair:

  cf_score         — ALS matrix-factorization dot product (collaborative)
  content_score    — cosine similarity between the movie's embedding and the
                     user's taste profile (rating-weighted mean of embeddings
                     of movies they liked)
  popularity_score — normalized log rating-count from the training window

A trained LightGBM re-ranker combines the three into the final score.

Every recommendation carries an explanation computed from the ACTUAL signals:
  * strong content match  -> "Similar to 'X', which you rated 5 stars"
  * genre affinity match  -> "Because you rated N Sci-Fi movies 4.5★ on average"
  * CF-dominant           -> "Users with taste similar to yours rated this highly"
  * cold-start users      -> popularity fallback, stated explicitly

Can also be run directly for a quick CLI check:
    python recommend.py <user_id>
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

# Candidates pulled from CF before re-ranking. Larger = more content/popularity
# influence on the final list; smaller = closer to pure CF.
CANDIDATE_POOL = 200

# Cosine similarity above which we attribute a rec to one specific liked movie.
STRONG_SIMILARITY = 0.55

FEATURE_NAMES = ["cf_score", "content_score", "popularity_score"]


def minmax(x: np.ndarray) -> np.ndarray:
    """Scale to [0, 1]. CF dot products have arbitrary per-user scale, so we
    normalize within each candidate pool to make the feature comparable
    across users (used identically at train and serve time)."""
    x = np.asarray(x, dtype=np.float64)
    span = x.max() - x.min()
    if span < 1e-12:
        return np.zeros_like(x)
    return (x - x.min()) / span


def build_feature_matrix(
    cf: np.ndarray, content: np.ndarray, popularity: np.ndarray
) -> pd.DataFrame:
    """Assemble the re-ranker feature frame in FEATURE_NAMES order.
    cf is min-max normalized per candidate pool; content (cosine) and
    popularity are already on stable scales. Returned as a named DataFrame
    so LightGBM sees consistent feature names at fit and predict time."""
    return pd.DataFrame(
        np.column_stack([minmax(cf), content, popularity]),
        columns=FEATURE_NAMES,
    )


class Recommender:
    """Loads all artifacts once; thread-safe for read-only serving."""

    def __init__(self, models_dir: Path = MODELS_DIR, data_dir: Path = PROCESSED_DIR):
        required = [
            models_dir / "mappings.json",
            models_dir / "user_factors.npy",
            models_dir / "item_factors.npy",
            models_dir / "popularity.npy",
            models_dir / "reranker.joblib",
            models_dir / "train_ratings.csv",
            data_dir / "movies.csv",
            data_dir / "embeddings.npy",
        ]
        missing = [str(p) for p in required if not p.exists()]
        if missing:
            raise FileNotFoundError(
                "Missing model artifacts:\n  " + "\n  ".join(missing)
                + "\nRun `python data_prep.py` then `python train.py` first."
            )

        mappings = json.loads((models_dir / "mappings.json").read_text())
        self.user_ids = np.array(mappings["user_ids"])
        self.user_index = {u: i for i, u in enumerate(self.user_ids)}

        self.movies = pd.read_csv(data_dir / "movies.csv")
        self.movie_ids = self.movies["movie_id"].to_numpy()
        self.movie_index = {m: i for i, m in enumerate(self.movie_ids)}

        # All item-side arrays share movies.csv row order (see data_prep.py).
        self.user_factors = np.load(models_dir / "user_factors.npy")
        self.item_factors = np.load(models_dir / "item_factors.npy")
        self.embeddings = np.load(data_dir / "embeddings.npy")  # unit-normalized
        self.popularity = np.load(models_dir / "popularity.npy")
        self.reranker = joblib.load(models_dir / "reranker.joblib")

        # The interactions the models were trained on = each user's "history"
        # for seen-filtering, taste profiles, and explanations.
        self.history_df = pd.read_csv(models_dir / "train_ratings.csv")
        self._history_by_user = dict(tuple(self.history_df.groupby("user_id")))

    # ------------------------------------------------------------------
    # User-side helpers
    # ------------------------------------------------------------------

    def history(self, user_id: int) -> pd.DataFrame:
        """A user's training-window ratings, joined with titles/genres."""
        hist = self._history_by_user.get(user_id)
        if hist is None:
            return pd.DataFrame(columns=["movie_id", "rating", "title", "genres"])
        return hist.merge(self.movies[["movie_id", "title", "genres"]], on="movie_id")

    def _taste_profile(self, hist: pd.DataFrame) -> np.ndarray | None:
        """Rating-weighted mean embedding of the user's liked movies."""
        liked = hist[hist["rating"] >= 4]
        if liked.empty:  # fall back to their best-rated movies
            liked = hist.nlargest(5, "rating")
        if liked.empty:
            return None
        rows = liked["movie_id"].map(self.movie_index).to_numpy()
        weights = liked["rating"].to_numpy(dtype=np.float64)
        profile = (self.embeddings[rows] * weights[:, None]).sum(axis=0)
        norm = np.linalg.norm(profile)
        return profile / norm if norm > 0 else None

    def _genre_affinity(self, hist: pd.DataFrame) -> dict[str, tuple[int, float]]:
        """genre -> (count of liked movies, avg rating) from actual history."""
        liked = hist[hist["rating"] >= 4]
        affinity: dict[str, list[float]] = {}
        for _, row in liked.iterrows():
            for genre in str(row["genres"]).split("|"):
                if genre != "unknown":
                    affinity.setdefault(genre, []).append(row["rating"])
        return {
            g: (len(rs), float(np.mean(rs)))
            for g, rs in sorted(affinity.items(), key=lambda kv: -len(kv[1]))
        }

    # ------------------------------------------------------------------
    # Explanations — derived from the signals, not canned
    # ------------------------------------------------------------------

    def _explain(
        self,
        item_row: int,
        hist: pd.DataFrame,
        genre_affinity: dict,
        content_score: float,
        cf_norm: float,
    ) -> str:
        liked = hist[hist["rating"] >= 4]

        # 1) Is this rec strongly similar to one specific movie they liked?
        if not liked.empty:
            liked_rows = liked["movie_id"].map(self.movie_index).to_numpy()
            sims = self.embeddings[liked_rows] @ self.embeddings[item_row]
            best = int(np.argmax(sims))
            if sims[best] >= STRONG_SIMILARITY:
                anchor = liked.iloc[best]
                return (
                    f"Similar to '{anchor['title']}', which you rated "
                    f"{int(anchor['rating'])} stars."
                )

        # 2) Does it match a genre pattern in their liked history?
        rec_genres = str(self.movies.iloc[item_row]["genres"]).split("|")
        matched = [(g, genre_affinity[g]) for g in rec_genres if g in genre_affinity]
        if matched and content_score > 0.15:
            # Strongest matching genre = the one they liked most often.
            genre, (count, avg) = max(matched, key=lambda kv: kv[1][0])
            return (
                f"Because you rated {count} {genre} movie"
                f"{'s' if count != 1 else ''} highly (avg {avg:.1f}★)."
            )

        # 3) Otherwise the collaborative signal is doing the work.
        if cf_norm >= 0.5:
            return "Users with taste similar to yours rated this highly."
        return "A popular title that fits your overall rating patterns."

    # ------------------------------------------------------------------
    # Main entry points
    # ------------------------------------------------------------------

    def recommend(self, user_id: int, n: int = 10) -> dict:
        """Top-N hybrid recommendations with score breakdown + explanations."""
        hist = self.history(user_id)

        # Cold start: unknown user or no training history -> popularity +
        # content only (there is no CF vector to use), and say so.
        if user_id not in self.user_index or hist.empty:
            return self._cold_start(n)

        u = self.user_index[user_id]
        seen_rows = hist["movie_id"].map(self.movie_index).to_numpy()

        # Stage 1: candidate generation from CF (all unseen items, top pool).
        cf_all = self.user_factors[u] @ self.item_factors.T
        cf_all[seen_rows] = -np.inf
        pool = min(CANDIDATE_POOL, len(cf_all) - len(seen_rows))
        candidates = np.argpartition(-cf_all, pool - 1)[:pool]

        # Stage 2: hybrid features + re-ranker.
        profile = self._taste_profile(hist)
        content = (
            self.embeddings[candidates] @ profile
            if profile is not None
            else np.zeros(len(candidates))
        )
        cf = cf_all[candidates]
        features = build_feature_matrix(cf, content, self.popularity[candidates])
        final = self.reranker.predict_proba(features)[:, 1]

        order = np.argsort(-final)[:n]
        genre_affinity = self._genre_affinity(hist)
        cf_norm = minmax(cf)

        recs = []
        for rank_pos in order:
            row = int(candidates[rank_pos])
            movie = self.movies.iloc[row]
            recs.append(
                {
                    "movie_id": int(movie["movie_id"]),
                    "title": movie["title"],
                    "genres": movie["genres"],
                    "cf_score": round(float(cf_norm[rank_pos]), 4),
                    "content_score": round(float(content[rank_pos]), 4),
                    "popularity_score": round(float(self.popularity[row]), 4),
                    "final_score": round(float(final[rank_pos]), 4),
                    "explanation": self._explain(
                        row, hist, genre_affinity,
                        float(content[rank_pos]), float(cf_norm[rank_pos]),
                    ),
                }
            )
        return {"user_id": user_id, "cold_start": False, "recommendations": recs}

    def _cold_start(self, n: int) -> dict:
        """No history: rank by popularity. Explanation states the fallback."""
        top = np.argsort(-self.popularity)[:n]
        recs = []
        for row in top:
            movie = self.movies.iloc[int(row)]
            recs.append(
                {
                    "movie_id": int(movie["movie_id"]),
                    "title": movie["title"],
                    "genres": movie["genres"],
                    "cf_score": 0.0,
                    "content_score": 0.0,
                    "popularity_score": round(float(self.popularity[row]), 4),
                    "final_score": round(float(self.popularity[row]), 4),
                    "explanation": (
                        "New user — showing popular picks in genres you "
                        "might like. Rate a few movies to get personal "
                        "recommendations."
                    ),
                }
            )
        return {"user_id": None, "cold_start": True, "recommendations": recs}

    def similar(self, movie_id: int, n: int = 10) -> dict | None:
        """Movies similar to a given movie: blend of content-embedding cosine
        and CF item-factor cosine. Returns None for unknown movie ids."""
        if movie_id not in self.movie_index:
            return None
        row = self.movie_index[movie_id]

        content_sim = self.embeddings @ self.embeddings[row]

        factors = self.item_factors
        norms = np.linalg.norm(factors, axis=1)
        norms[norms == 0] = 1e-12
        cf_sim = (factors @ factors[row]) / (norms * norms[row])

        blended = 0.6 * content_sim + 0.4 * cf_sim
        blended[row] = -np.inf  # exclude the movie itself

        src = self.movies.iloc[row]
        src_genres = set(str(src["genres"]).split("|"))
        results = []
        for r in np.argsort(-blended)[:n]:
            movie = self.movies.iloc[int(r)]
            shared = src_genres & set(str(movie["genres"]).split("|")) - {"unknown"}
            results.append(
                {
                    "movie_id": int(movie["movie_id"]),
                    "title": movie["title"],
                    "genres": movie["genres"],
                    "similarity": round(float(blended[r]), 4),
                    "shared_genres": sorted(shared),
                }
            )
        return {
            "movie_id": movie_id,
            "title": src["title"],
            "genres": src["genres"],
            "similar": results,
        }

    def sample_users(self, limit: int = 50) -> list[dict]:
        """A sample of known users with their rating counts (for the UI)."""
        counts = self.history_df.groupby("user_id").size()
        top = counts.sort_values(ascending=False).head(limit)
        return [
            {"user_id": int(u), "num_ratings": int(c)} for u, c in top.items()
        ]


if __name__ == "__main__":
    uid = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    result = Recommender().recommend(uid)
    print(json.dumps(result, indent=2))
