"""
streamlit_app.py — Frontend for the hybrid recommender.

Talks to the FastAPI service (URL from the API_URL env var, default
http://localhost:8000). Pick a user, see their top-rated history for context,
and their top-10 recommendations with the explanation next to each one.

Run:
    streamlit run streamlit_app.py
"""

import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Hybrid Movie Recommender", page_icon="🎬", layout="wide")
st.title("🎬 Hybrid Movie Recommender")
st.caption(
    "ALS collaborative filtering + MiniLM content embeddings + popularity, "
    "combined by a LightGBM re-ranker — with an explanation for every pick."
)


def api_get(path: str, **params) -> dict | None:
    """GET from the API with friendly error handling."""
    try:
        resp = requests.get(f"{API_URL}{path}", params=params, timeout=30)
    except requests.ConnectionError:
        st.error(f"Cannot reach the API at {API_URL}. Is `uvicorn app:app` running?")
        return None
    if resp.status_code == 404:
        return {}
    if not resp.ok:
        st.error(f"API error {resp.status_code}: {resp.text}")
        return None
    return resp.json()


# ---------------------------------------------------------------------------
# Sidebar: user selection
# ---------------------------------------------------------------------------

st.sidebar.header("Pick a user")

users_payload = api_get("/users", limit=200)
known_users = users_payload.get("users", []) if users_payload else []

mode = st.sidebar.radio(
    "User", ["Known user", "Custom / new user id"],
    help="A custom id with no history demonstrates the cold-start fallback.",
)
if mode == "Known user" and known_users:
    labels = {f"User {u['user_id']} ({u['num_ratings']} ratings)": u["user_id"]
              for u in known_users}
    user_id = labels[st.sidebar.selectbox("Select", list(labels))]
else:
    user_id = st.sidebar.number_input("User id", min_value=1, value=99999, step=1)

n_recs = st.sidebar.slider("Number of recommendations", 5, 20, 10)

st.sidebar.divider()
st.sidebar.header("Similar movies")
similar_movie_id = st.sidebar.number_input(
    "Movie id (try 50 = Star Wars)", min_value=1, value=50, step=1
)
show_similar = st.sidebar.button("Find similar movies")

# ---------------------------------------------------------------------------
# Main: history + recommendations
# ---------------------------------------------------------------------------

left, right = st.columns([1, 2], gap="large")

with left:
    st.subheader("What this user liked")
    hist = api_get(f"/history/{user_id}", limit=12)
    if hist:
        st.caption(f"{hist['num_ratings']} ratings in the training window — top rated:")
        for m in hist["top_rated"]:
            st.markdown(
                f"**{'★' * int(m['rating'])}** {m['title']}  \n"
                f":gray[{m['genres'].replace('|', ' · ')}]"
            )
    else:
        st.info("No rating history for this user — cold-start mode.")

with right:
    st.subheader(f"Top {n_recs} recommendations")
    payload = api_get(f"/recommend/{user_id}", n=n_recs)
    if payload:
        if payload.get("cold_start"):
            st.warning("Cold-start user: falling back to popularity + content only.")
        for i, rec in enumerate(payload.get("recommendations", []), start=1):
            with st.container(border=True):
                title_col, score_col = st.columns([4, 1])
                with title_col:
                    st.markdown(
                        f"**{i}. {rec['title']}**  \n"
                        f":gray[{rec['genres'].replace('|', ' · ')}]"
                    )
                    st.markdown(f"💡 *{rec['explanation']}*")
                with score_col:
                    st.metric("Score", f"{rec['final_score']:.3f}")
                with st.expander("Score breakdown"):
                    st.write(
                        {
                            "cf_score (collaborative)": rec["cf_score"],
                            "content_score (embedding sim)": rec["content_score"],
                            "popularity_score": rec["popularity_score"],
                            "final_score (re-ranker)": rec["final_score"],
                        }
                    )

# ---------------------------------------------------------------------------
# Similar-movies panel
# ---------------------------------------------------------------------------

if show_similar:
    st.divider()
    sim = api_get(f"/similar/{similar_movie_id}", n=10)
    if sim == {}:
        st.error(f"Movie id {similar_movie_id} not found.")
    elif sim:
        st.subheader(f"Movies similar to “{sim['title']}”")
        st.caption(sim["genres"].replace("|", " · "))
        for m in sim["similar"]:
            shared = ", ".join(m["shared_genres"]) or "—"
            st.markdown(
                f"- **{m['title']}** :gray[(similarity {m['similarity']:.3f}, "
                f"shared genres: {shared})]"
            )
