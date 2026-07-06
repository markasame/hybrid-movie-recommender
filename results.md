# Evaluation Results — Hybrid Recommender vs. CF-only Baseline

Generated: 2026-07-06 02:49
Dataset: MovieLens 100K · Temporal split per user (base 70,012 /
rerank 9,988 / test 20,000 ratings)
Evaluated on 907 test users (those with >= 1 movie rated
>= 4 in their held-out future window).

| Model | Precision@10 | Recall@10 |
|---|---|---|
| CF-only (ALS) | 0.0946 | 0.1284 |
| **Hybrid (ALS + content + popularity, LightGBM re-rank)** | **0.1062** | **0.1336** |
| Lift | +12.2% | +4.1% |

## Method
- **Split:** each user's ratings ordered by timestamp; first ~70% train the
  ALS/popularity/content models ("base"), next ~10% provide re-ranker labels,
  last ~20% are held out for this evaluation. No future data leaks backward.
- **Relevance:** a held-out movie counts as relevant if the user rated it
  >= 4.
- **CF-only baseline:** rank all unseen movies by the ALS score, take top 10.
- **Hybrid:** take the top 200 ALS candidates, re-rank with
  LightGBM over [cf_score, content_score, popularity_score], take top 10.
