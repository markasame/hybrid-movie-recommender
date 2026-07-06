"""
app.py — FastAPI service exposing the hybrid recommender.

Endpoints:
  GET /health                 — liveness + model status
  GET /users?limit=50         — sample of known user ids (for the UI picker)
  GET /history/{user_id}      — a user's training-window ratings
  GET /recommend/{user_id}?n= — top-N hybrid recommendations w/ explanations
  GET /similar/{movie_id}?n=  — movies similar to a given movie

Run:
    uvicorn app:app --reload
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query

from recommend import Recommender

recommender: Recommender | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load all model artifacts once at startup."""
    global recommender
    try:
        recommender = Recommender()
    except FileNotFoundError as exc:
        # Keep the app up so /health can report what's wrong.
        print(f"WARNING: {exc}")
    yield


app = FastAPI(
    title="Hybrid Movie Recommender",
    description="ALS collaborative filtering + content embeddings + "
                "popularity, combined by a LightGBM re-ranker. MovieLens 100K.",
    version="1.0.0",
    lifespan=lifespan,
)


def get_recommender() -> Recommender:
    if recommender is None:
        raise HTTPException(
            status_code=503,
            detail="Models not loaded. Run `python data_prep.py` and "
                   "`python train.py`, then restart the API.",
        )
    return recommender


@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": recommender is not None}


@app.get("/users")
def users(limit: int = Query(50, ge=1, le=500)):
    """Known users (sorted by rating count) so the UI can offer a picker."""
    return {"users": get_recommender().sample_users(limit)}


@app.get("/history/{user_id}")
def history(user_id: int, limit: int = Query(15, ge=1, le=200)):
    """The ratings the model actually trained on for this user."""
    hist = get_recommender().history(user_id)
    if hist.empty:
        raise HTTPException(status_code=404, detail=f"No history for user {user_id}")
    top = hist.sort_values("rating", ascending=False).head(limit)
    return {
        "user_id": user_id,
        "num_ratings": len(hist),
        "top_rated": top[["movie_id", "title", "genres", "rating"]].to_dict("records"),
    }


@app.get("/recommend/{user_id}")
def recommend(user_id: int, n: int = Query(10, ge=1, le=50)):
    """Top-N recommendations with per-signal score breakdown + explanation.
    Unknown users get a popularity/content cold-start list (cold_start=true)."""
    return get_recommender().recommend(user_id, n=n)


@app.get("/similar/{movie_id}")
def similar(movie_id: int, n: int = Query(10, ge=1, le=50)):
    result = get_recommender().similar(movie_id, n=n)
    if result is None:
        raise HTTPException(status_code=404, detail=f"Unknown movie_id {movie_id}")
    return result
