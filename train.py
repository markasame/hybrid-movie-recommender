"""
train.py — Train the hybrid recommender and evaluate it against a CF baseline.

Pipeline:
  1. TEMPORAL split per user (not random — simulates a real recommender that
     must predict *future* interactions):
        base   (first ~70% of each user's ratings by timestamp) -> trains ALS,
               popularity, and content taste profiles
        rerank (next ~10%) -> labels for the LightGBM re-ranker
        test   (last ~20%) -> held out for final evaluation only
  2. Train ALS matrix factorization (implicit library, CPU).
  3. Build re-ranker training set: positives = rerank-window movies rated >=4;
     negatives = rerank-window movies rated <=3 plus sampled unseen movies.
     Features per (user, movie): cf_score, content_score, popularity_score —
     all computed from BASE data only, so the re-ranker learns from signals
     that were available before the interactions it predicts.
  4. Train LightGBM classifier as the re-ranker.
  5. Evaluate Precision@10 / Recall@10 on the test window:
     CF-only baseline vs. hybrid (CF candidates -> re-ranked). Write results.md.
  6. Save all artifacts to ./models.

Usage:
    python train.py [--force]
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # silence implicit warning

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
RESULTS_PATH = BASE_DIR / "results.md"

from recommend import build_feature_matrix, minmax  # shared feature logic

SEED = 42
ALS_FACTORS = 64
ALS_ITERATIONS = 20
ALS_REGULARIZATION = 0.05
CONFIDENCE_ALPHA = 2.0  # confidence = 1 + alpha * rating
NEGATIVES_PER_POSITIVE = 4
CANDIDATE_POOL = 200  # keep in sync with recommend.CANDIDATE_POOL
K_EVAL = 10
RELEVANT_THRESHOLD = 4  # test items rated >= 4 count as "relevant"


# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------

def temporal_split(ratings: pd.DataFrame) -> pd.DataFrame:
    """Tag each rating base/rerank/test, per user, ordered by timestamp."""
    ratings = ratings.sort_values(["user_id", "timestamp"]).reset_index(drop=True)
    split = np.empty(len(ratings), dtype=object)

    pos = 0
    for _, group in ratings.groupby("user_id", sort=False):
        n = len(group)
        # ml-100k guarantees >= 20 ratings/user, but stay safe for other data.
        n_test = max(1, int(round(n * 0.2))) if n >= 5 else 0
        n_rerank = max(1, int(round(n * 0.1))) if n >= 10 else 0
        n_base = n - n_test - n_rerank
        split[pos : pos + n_base] = "base"
        split[pos + n_base : pos + n_base + n_rerank] = "rerank"
        split[pos + n_base + n_rerank : pos + n] = "test"
        pos += n

    ratings["split"] = split
    return ratings


# ---------------------------------------------------------------------------
# CF model
# ---------------------------------------------------------------------------

def train_als(base: pd.DataFrame, n_users: int, n_items: int,
              user_index: dict, movie_index: dict):
    """Train implicit-feedback ALS on the base window."""
    import implicit  # imported here so --help works without the package

    confidence = 1.0 + CONFIDENCE_ALPHA * base["rating"].to_numpy(np.float32)
    user_items = sparse.csr_matrix(
        (
            confidence,
            (
                base["user_id"].map(user_index),
                base["movie_id"].map(movie_index),
            ),
        ),
        shape=(n_users, n_items),
    )
    model = implicit.als.AlternatingLeastSquares(
        factors=ALS_FACTORS,
        regularization=ALS_REGULARIZATION,
        iterations=ALS_ITERATIONS,
        random_state=SEED,
        use_gpu=False,  # laptop-CPU friendly, per project constraints
    )
    model.fit(user_items)
    return np.asarray(model.user_factors), np.asarray(model.item_factors)


# ---------------------------------------------------------------------------
# Content + popularity signals (from base window only)
# ---------------------------------------------------------------------------

def build_popularity(base: pd.DataFrame, movie_index: dict, n_items: int) -> np.ndarray:
    counts = np.zeros(n_items)
    vc = base["movie_id"].value_counts()
    counts[[movie_index[m] for m in vc.index]] = vc.to_numpy()
    logged = np.log1p(counts)
    return (logged / logged.max()).astype(np.float32)


def build_taste_profiles(
    base: pd.DataFrame, embeddings: np.ndarray, movie_index: dict, n_users: int,
    user_index: dict,
) -> np.ndarray:
    """Per-user unit vector: rating-weighted mean embedding of liked movies.
    Users with no likes in base get a zero vector (content_score = 0)."""
    profiles = np.zeros((n_users, embeddings.shape[1]), dtype=np.float32)
    liked = base[base["rating"] >= 4]
    for user_id, group in liked.groupby("user_id"):
        rows = group["movie_id"].map(movie_index).to_numpy()
        weights = group["rating"].to_numpy(np.float32)
        vec = (embeddings[rows] * weights[:, None]).sum(axis=0)
        norm = np.linalg.norm(vec)
        if norm > 0:
            profiles[user_index[user_id]] = vec / norm
    return profiles


# ---------------------------------------------------------------------------
# Re-ranker
# ---------------------------------------------------------------------------

def build_reranker_dataset(
    rerank: pd.DataFrame,
    seen_by_user: dict[int, set],
    user_factors: np.ndarray,
    item_factors: np.ndarray,
    profiles: np.ndarray,
    popularity: np.ndarray,
    user_index: dict,
    movie_index: dict,
    n_items: int,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Per user: label rerank-window items (>=4 star -> 1, else 0) and add
    sampled unseen movies as extra negatives. Features come from base-only
    models, computed over the user's whole labeled pool so the per-pool CF
    normalization matches serving."""
    X_parts, y_parts = [], []

    for user_id, group in rerank.groupby("user_id"):
        u = user_index[user_id]
        pos_rows = group.loc[group["rating"] >= RELEVANT_THRESHOLD, "movie_id"]
        pos_rows = pos_rows.map(movie_index).to_numpy()
        hard_neg = group.loc[group["rating"] < RELEVANT_THRESHOLD, "movie_id"]
        hard_neg = hard_neg.map(movie_index).to_numpy()
        if len(pos_rows) == 0:
            continue

        # Random unseen movies as easy negatives.
        excluded = seen_by_user.get(user_id, set()) | set(pos_rows) | set(hard_neg)
        n_random = len(pos_rows) * NEGATIVES_PER_POSITIVE
        random_neg = [
            r for r in rng.choice(n_items, size=n_random * 2, replace=False)
            if r not in excluded
        ][:n_random]

        rows = np.concatenate([pos_rows, hard_neg, np.array(random_neg, dtype=int)])
        labels = np.concatenate([
            np.ones(len(pos_rows)),
            np.zeros(len(hard_neg) + len(random_neg)),
        ])

        cf = user_factors[u] @ item_factors[rows].T
        content = embeddings_dot(profiles[u], rows)
        X_parts.append(build_feature_matrix(cf, content, popularity[rows]))
        y_parts.append(labels)

    return pd.concat(X_parts, ignore_index=True), np.concatenate(y_parts)


# Set by main() so helpers can share the loaded embedding matrix.
_EMBEDDINGS: np.ndarray | None = None


def embeddings_dot(profile: np.ndarray, rows: np.ndarray) -> np.ndarray:
    return _EMBEDDINGS[rows] @ profile


def train_reranker(X: pd.DataFrame, y: np.ndarray):
    from lightgbm import LGBMClassifier

    model = LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=30,
        random_state=SEED,
        verbose=-1,
    )
    model.fit(X, y)
    return model


# ---------------------------------------------------------------------------
# Evaluation: Precision@K / Recall@K on the test window
# ---------------------------------------------------------------------------

def evaluate(
    test: pd.DataFrame,
    seen_by_user: dict[int, set],
    user_factors: np.ndarray,
    item_factors: np.ndarray,
    profiles: np.ndarray,
    popularity: np.ndarray,
    reranker,
    user_index: dict,
    movie_index: dict,
    n_items: int,
    k: int = K_EVAL,
) -> dict:
    relevant_by_user = {
        uid: set(g.loc[g["rating"] >= RELEVANT_THRESHOLD, "movie_id"].map(movie_index))
        for uid, g in test.groupby("user_id")
    }

    metrics = {"cf": {"p": [], "r": []}, "hybrid": {"p": [], "r": []}}

    for user_id, relevant in relevant_by_user.items():
        if not relevant or user_id not in user_index:
            continue
        u = user_index[user_id]
        seen = seen_by_user.get(user_id, set())

        cf_all = user_factors[u] @ item_factors.T
        cf_all[list(seen)] = -np.inf

        # CF-only baseline: straight top-k by factorization score.
        cf_top = np.argpartition(-cf_all, k)[:k]
        cf_top = cf_top[np.argsort(-cf_all[cf_top])]

        # Hybrid: top candidate pool from CF, re-ranked by LightGBM.
        pool = min(CANDIDATE_POOL, n_items - len(seen))
        candidates = np.argpartition(-cf_all, pool - 1)[:pool]
        features = build_feature_matrix(
            cf_all[candidates],
            embeddings_dot(profiles[u], candidates),
            popularity[candidates],
        )
        scores = reranker.predict_proba(features)[:, 1]
        hybrid_top = candidates[np.argsort(-scores)[:k]]

        for name, top in (("cf", cf_top), ("hybrid", hybrid_top)):
            hits = len(set(top.tolist()) & relevant)
            metrics[name]["p"].append(hits / k)
            metrics[name]["r"].append(hits / len(relevant))

    n_users_evaluated = len(metrics["cf"]["p"])
    return {
        "n_users": n_users_evaluated,
        "cf": {
            f"precision@{k}": float(np.mean(metrics["cf"]["p"])),
            f"recall@{k}": float(np.mean(metrics["cf"]["r"])),
        },
        "hybrid": {
            f"precision@{k}": float(np.mean(metrics["hybrid"]["p"])),
            f"recall@{k}": float(np.mean(metrics["hybrid"]["r"])),
        },
    }


def write_results(results: dict, split_sizes: dict) -> None:
    k = K_EVAL
    cf_p = results["cf"][f"precision@{k}"]
    cf_r = results["cf"][f"recall@{k}"]
    hy_p = results["hybrid"][f"precision@{k}"]
    hy_r = results["hybrid"][f"recall@{k}"]
    lift_p = (hy_p / cf_p - 1) * 100 if cf_p else float("nan")
    lift_r = (hy_r / cf_r - 1) * 100 if cf_r else float("nan")

    RESULTS_PATH.write_text(
        f"""# Evaluation Results — Hybrid Recommender vs. CF-only Baseline

Generated: {datetime.now():%Y-%m-%d %H:%M}
Dataset: MovieLens 100K · Temporal split per user (base {split_sizes['base']:,} /
rerank {split_sizes['rerank']:,} / test {split_sizes['test']:,} ratings)
Evaluated on {results['n_users']} test users (those with >= 1 movie rated
>= {RELEVANT_THRESHOLD} in their held-out future window).

| Model | Precision@{k} | Recall@{k} |
|---|---|---|
| CF-only (ALS) | {cf_p:.4f} | {cf_r:.4f} |
| **Hybrid (ALS + content + popularity, LightGBM re-rank)** | **{hy_p:.4f}** | **{hy_r:.4f}** |
| Lift | {lift_p:+.1f}% | {lift_r:+.1f}% |

## Method
- **Split:** each user's ratings ordered by timestamp; first ~70% train the
  ALS/popularity/content models ("base"), next ~10% provide re-ranker labels,
  last ~20% are held out for this evaluation. No future data leaks backward.
- **Relevance:** a held-out movie counts as relevant if the user rated it
  >= {RELEVANT_THRESHOLD}.
- **CF-only baseline:** rank all unseen movies by the ALS score, take top {k}.
- **Hybrid:** take the top {CANDIDATE_POOL} ALS candidates, re-rank with
  LightGBM over [cf_score, content_score, popularity_score], take top {k}.
""",
        encoding="utf-8",
    )
    print(f"Wrote {RESULTS_PATH}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(force: bool = False) -> None:
    global _EMBEDDINGS

    if not force and (MODELS_DIR / "reranker.joblib").exists():
        print("Models already trained (use --force to retrain).")
        return

    for f in ("ratings.csv", "movies.csv", "embeddings.npy"):
        if not (PROCESSED_DIR / f).exists():
            raise RuntimeError(f"Missing {PROCESSED_DIR / f} — run data_prep.py first.")

    MODELS_DIR.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)

    ratings = pd.read_csv(PROCESSED_DIR / "ratings.csv")
    movies = pd.read_csv(PROCESSED_DIR / "movies.csv")
    _EMBEDDINGS = np.load(PROCESSED_DIR / "embeddings.npy")

    user_ids = np.sort(ratings["user_id"].unique())
    user_index = {u: i for i, u in enumerate(user_ids)}
    movie_index = {m: i for i, m in enumerate(movies["movie_id"])}
    n_users, n_items = len(user_ids), len(movies)

    print("Splitting temporally per user...")
    ratings = temporal_split(ratings)
    base = ratings[ratings["split"] == "base"]
    rerank = ratings[ratings["split"] == "rerank"]
    test = ratings[ratings["split"] == "test"]
    split_sizes = {"base": len(base), "rerank": len(rerank), "test": len(test)}
    print(f"  base={len(base)}  rerank={len(rerank)}  test={len(test)}")

    print(f"Training ALS ({ALS_FACTORS} factors, {ALS_ITERATIONS} iterations)...")
    user_factors, item_factors = train_als(
        base, n_users, n_items, user_index, movie_index
    )

    print("Building popularity + content taste profiles from base window...")
    popularity = build_popularity(base, movie_index, n_items)
    profiles = build_taste_profiles(base, _EMBEDDINGS, movie_index, n_users, user_index)

    # Items each user has interacted with during training (base + rerank):
    # excluded from recommendations and from negative sampling.
    train_interactions = pd.concat([base, rerank])
    seen_by_user = {
        uid: set(g["movie_id"].map(movie_index))
        for uid, g in train_interactions.groupby("user_id")
    }

    print("Building re-ranker training set from rerank window...")
    X, y = build_reranker_dataset(
        rerank, seen_by_user, user_factors, item_factors, profiles,
        popularity, user_index, movie_index, n_items, rng,
    )
    print(f"  {len(y)} examples ({int(y.sum())} positives). Training LightGBM...")
    reranker = train_reranker(X, y)

    print("Evaluating on held-out test window...")
    results = evaluate(
        test, seen_by_user, user_factors, item_factors, profiles,
        popularity, reranker, user_index, movie_index, n_items,
    )
    print(json.dumps(results, indent=2))
    write_results(results, split_sizes)

    print("Saving artifacts to ./models ...")
    np.save(MODELS_DIR / "user_factors.npy", user_factors)
    np.save(MODELS_DIR / "item_factors.npy", item_factors)
    np.save(MODELS_DIR / "popularity.npy", popularity)
    joblib.dump(reranker, MODELS_DIR / "reranker.joblib")
    (MODELS_DIR / "mappings.json").write_text(
        json.dumps({"user_ids": user_ids.tolist(),
                    "movie_ids": movies["movie_id"].tolist()})
    )
    # Serving-time "history" = everything the models saw (base + rerank).
    train_interactions[["user_id", "movie_id", "rating", "timestamp"]].to_csv(
        MODELS_DIR / "train_ratings.csv", index=False
    )
    print("Training complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Retrain even if models exist")
    args = parser.parse_args()
    try:
        main(force=args.force)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
