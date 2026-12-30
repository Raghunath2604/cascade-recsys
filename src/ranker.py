"""Stage 2 - precision ranker (LightGBM LambdaRank, with a scikit-learn fallback).

Training data is built from the RANKER window: candidates are retrieved with the tower trained on the
TOWER window (index as of T1, features as of T1) and labelled with what users did in [T1, T2).
This keeps the ranker from ever seeing candidates the tower had overfit on.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

from .features import FEATURE_NAMES, FeatureStore
from .utils import get_logger
from .vector_index import retrieve_batch

log = get_logger("ranker")


class Ranker:
    def __init__(self, cfg: dict, seed: int = 42) -> None:
        self.cfg, self.seed = cfg, seed
        self.kind = cfg["type"]
        self.model = None

    def fit(self, X, y, group, Xv=None, yv=None, gv=None) -> "Ranker":
        c = self.cfg
        if self.kind == "lightgbm":
            import lightgbm as lgb

            self.model = lgb.LGBMRanker(
                objective="lambdarank", n_estimators=c["n_estimators"], learning_rate=c["learning_rate"],
                num_leaves=c["num_leaves"], min_child_samples=c["min_child_samples"], subsample=c["subsample"],
                subsample_freq=1, colsample_bytree=c["colsample_bytree"], random_state=self.seed, n_jobs=-1, verbose=-1)
            kw = {}
            if Xv is not None:
                kw = dict(eval_set=[(Xv, yv)], eval_group=[gv], eval_at=[10],
                          callbacks=[lgb.early_stopping(c["early_stopping_rounds"], verbose=False)])
            self.model.fit(X, y, group=group, **kw)
        elif self.kind == "sklearn":
            from sklearn.ensemble import HistGradientBoostingClassifier

            self.model = HistGradientBoostingClassifier(
                max_iter=c["n_estimators"], learning_rate=max(c["learning_rate"], 0.08), max_leaf_nodes=c["num_leaves"],
                early_stopping=True, validation_fraction=0.1, n_iter_no_change=15, random_state=self.seed)
            self.model.fit(X, (y > 0).astype(int), sample_weight=np.where(y > 0, y, 1.0))
        else:
            raise ValueError(f"Unknown ranker.type {self.kind}")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.kind == "sklearn":
            return self.model.predict_proba(X)[:, 1]
        # Single-threaded prediction avoids thread-pool oversubscription under concurrent asyncio.to_thread calls.
        booster = getattr(self.model, "booster_", None)
        if booster is not None:
            return booster.predict(X, num_threads=1)
        return self.model.predict(X, num_threads=1)

    def feature_importance(self) -> dict[str, float]:
        imp = getattr(self.model, "feature_importances_", None)
        if imp is None:
            return {}
        return dict(sorted(zip(FEATURE_NAMES, map(float, imp)), key=lambda kv: -kv[1]))

    def save(self, path: str | Path) -> None:
        joblib.dump({"kind": self.kind, "model": self.model, "cfg": self.cfg}, path)

    @staticmethod
    def load(path: str | Path) -> "Ranker":
        blob = joblib.load(path)
        r = Ranker(blob["cfg"])
        r.kind, r.model = blob["kind"], blob["model"]
        return r


def build_ranker_dataset(users, encoder, index, store: FeatureStore, positives: dict, cfg: dict):
    """Retrieve candidates per user, attach features and graded labels. Returns X, y, group sizes, stats."""
    hist_len, top_k = cfg["data"]["history_len"], cfg["retrieval"]["top_k"]
    users = [u for u in users if store.has_user(u) and len(store.history(u, hist_len))]
    hists = [store.history(u, hist_len) for u in users]
    X_parts, y_parts, groups, kept = [], [], [], []
    found = total = 0
    for s in range(0, len(users), 2000):
        us, hs = users[s:s + 2000], hists[s:s + 2000]
        vecs = encoder.encode_users(hs)
        cands = retrieve_batch(index, vecs, top_k, [store.seen_items(u) for u in us])
        for u, (ids, sc) in zip(us, cands):
            if len(ids) == 0:
                continue
            pos = positives.get(u, {})
            y = np.array([pos.get(int(i), 0) for i in ids], dtype=np.int32)
            X_parts.append(store.pair_features(u, ids, sc))
            y_parts.append(y)
            groups.append(len(ids))
            kept.append(u)
            found += int((y > 0).sum())
            total += len(pos)
    X = np.vstack(X_parts) if X_parts else np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)
    y = np.concatenate(y_parts) if y_parts else np.zeros(0, dtype=np.int32)
    stats = {"users": len(kept), "rows": int(len(y)), "positive_rate": float((y > 0).mean()) if len(y) else 0.0,
             "candidate_recall": found / max(total, 1)}
    return X, y, np.array(groups), kept, stats


def train_ranker(X, y, groups, cfg: dict, seed: int) -> tuple[Ranker, dict]:
    """User-level train/validation split (groups stay intact) + LambdaRank training."""
    rng = np.random.default_rng(seed)
    n_groups = len(groups)
    is_val = rng.random(n_groups) < cfg["ranker"]["val_user_frac"]
    offsets = np.r_[0, np.cumsum(groups)]
    row_val = np.repeat(is_val, groups)
    tr, va = ~row_val, row_val
    ranker = Ranker(cfg["ranker"], seed).fit(X[tr], y[tr], groups[~is_val], X[va], y[va], groups[is_val])
    from evaluation.offline_metrics import ndcg_at_k

    n_groups_with_pos = sum(1 for g in np.flatnonzero(is_val) if (y[offsets[g]:offsets[g + 1]] > 0).any())

    def mean_ndcg(score_fn) -> float:
        vals = []
        for g in np.flatnonzero(is_val):
            sl = slice(offsets[g], offsets[g + 1])
            rel = {int(j) for j in np.flatnonzero(y[sl] > 0)}
            if rel:
                vals.append(ndcg_at_k(score_fn(X[sl], sl), rel, 10))
        return float(np.mean(vals)) if vals else float("nan")

    base = mean_ndcg(lambda x, sl: np.arange(len(x)))
    new = mean_ndcg(lambda x, sl: np.argsort(-ranker.predict(x), kind="stable"))
    info = {"val_ndcg@10_retrieval_order": base, "val_ndcg@10_ranker": new, "val_groups_with_positive": n_groups_with_pos,
            "note": "conditional on >=1 retrieved positive and based on few groups: noisy; use evaluation/ablation for the "
                    "out-of-time comparison", "feature_importance": ranker.feature_importance()}
    log.info("ranker validation NDCG@10: retrieval order %.4f -> ranker %.4f (%d validation groups with a positive; noisy)",
             base, new, n_groups_with_pos)
    return ranker, info
