"""Streamlit demo dashboard for Cascade RecSys: live slates, bandit exploration, latency & eval reports.

    streamlit run ui/app.py        (expects the API at $API_URL, default http://localhost:8000)
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import requests
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")
REPORTS_DIR = Path(os.getenv("REPORTS_DIR", "reports"))

st.set_page_config(page_title="Cascade RecSys", layout="wide")
st.title("Cascade RecSys — Two-Stage Behavioural Recommender")
st.caption("Two-Tower retrieval (Qdrant) -> LightGBM LambdaRank -> Thompson Sampling exploration · Redis cache · FastAPI")


def call(method: str, path: str, **kw):
    try:
        r = requests.request(method, f"{API}{path}", timeout=10, **kw)
        r.raise_for_status()
        return r.json()
    except Exception as exc:  # noqa: BLE001
        st.error(f"API call failed ({method} {path}): {exc}")
        st.stop()


def call_text(path: str) -> str:
    try:
        r = requests.get(f"{API}{path}", timeout=10)
        r.raise_for_status()
        return r.text
    except Exception as exc:  # noqa: BLE001
        return f"Unavailable: {exc}"


with st.sidebar:
    st.header("Request")
    if "users" not in st.session_state:
        st.session_state.users = call("GET", "/sample_users", params={"n": 50})["user_ids"]
    if st.button("Random user with history"):
        st.session_state.uid = random.choice(st.session_state.users)
    uid = st.number_input("user_id", value=int(st.session_state.get("uid", st.session_state.users[0])), step=1)
    k = st.slider("slots (k)", 5, 20, 10)
    explore = st.toggle("Thompson exploration", True)
    use_cache = st.toggle("Use cache", True)
    st.divider()
    st.subheader("Service Health")
    st.json(call("GET", "/health"), expanded=True)

tab_live, tab_eval, tab_metrics = st.tabs(["Live Recommendations", "Evaluation Reports", "Prometheus Metrics"])

with tab_live:
    res = call("POST", "/recommend", json={"user_id": int(uid), "k": k, "explore": explore, "use_cache": use_cache})
    st.subheader(f"Recommendations for user {res['user_id']}  ·  path: `{res['source']}`")
    cols = st.columns(5)
    t = res["timings_ms"]
    cols[0].metric("Total latency", f"{t.get('total_ms', 0):.2f} ms")
    cols[1].metric("Cache", "HIT" if res["cache_hit"] else "MISS")
    cols[2].metric("Retrieval", f"{t.get('retrieval_ms', 0):.2f} ms")
    cols[3].metric("Ranking", f"{t.get('rank_ms', 0):.2f} ms")
    cols[4].metric("Bandit", f"{t.get('bandit_ms', 0):.2f} ms")

    for it in res["items"]:
        c = st.columns([1, 2, 2, 2, 2, 3])
        c[0].write(f"**#{it['position'] + 1}**")
        c[1].write(f"item `{it['item_id']}`")
        c[2].write("explore" if it["source"] == "explore" else "exploit")
        c[3].write(f"cat {it['category_id']}" + (" · cold" if it["is_cold"] else ""))
        c[4].write(f"score {it['score']:.3f}" + (f" · theta={it['theta']:.3f}" if it["theta"] is not None else ""))
        if c[5].button("simulate click", key=f"click_{it['position']}_{it['item_id']}"):
            fb = call("POST", "/feedback", json={"user_id": int(uid), "item_id": it["item_id"], "clicked": True})
            st.toast(f"item {fb['item_id']}: {fb['clicks']} clicks / {fb['impressions']} impressions")

    explore_items = [i for i in res["items"] if i["source"] == "explore"]
    if explore_items:
        st.subheader("Bandit posteriors for explored items — Beta(alpha, beta)")
        st.dataframe([call("GET", f"/bandit/{i['item_id']}") for i in explore_items], width="stretch")
        st.caption("Click an explored item a few times and reload: its posterior mean rises and it is picked more often.")

with tab_eval:
    md_files = sorted(REPORTS_DIR.glob("*.md"))
    if not md_files:
        st.info("No evaluation reports found yet in `reports/`. Run `make eval` to generate them.")
    for md in md_files:
        st.markdown(md.read_text(encoding="utf-8"))
        st.divider()

with tab_metrics:
    st.code(call_text("/metrics"), language="text")
