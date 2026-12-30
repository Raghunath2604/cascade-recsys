"""Baselines + the dependency-light retriever.

PopularityPolicy : recency-weighted popularity, excludes items the user already saw.
SvdEncoder       : truncated-SVD matrix factorisation exposing the same encoder interface as the
                   two-tower model (encode_items / encode_users), so every downstream stage
                   (index, ranker, bandit, API) works unchanged without PyTorch.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

from .features import CatalogTable, FeatureStore
from .utils import load_pickle, save_pickle


class PopularityPolicy:
    name = "popularity"

    def __init__(self, store: FeatureStore, exclude_seen: bool = True) -> None:
        self.store, self.exclude_seen = store, exclude_seen

    def recommend(self, uid: int, k: int) -> np.ndarray:
        order = self.store.pop_order
        seen = self.store.seen_items(uid) if self.exclude_seen else np.zeros(0, dtype=np.int64)
        m = k + len(seen) + 5
        while True:
            head = order[:m]
            out = head[~np.isin(head, seen)] if len(seen) else head
            if len(out) >= k or m >= len(order):
                return out[:k]
            m *= 2


def _l2(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


class SvdEncoder:
    name = "svd"

    def __init__(self, dim: int = 64, seed: int = 42, decay: float = 0.85) -> None:
        self.dim, self.seed, self.decay = dim, seed, decay
        self.table: CatalogTable | None = None
        self.item_vecs: np.ndarray = np.zeros((0, dim), dtype=np.float32)

    def fit(self, events_tower: pd.DataFrame, catalog: pd.DataFrame, grades: dict) -> "SvdEncoder":
        self.table = CatalogTable.from_df(catalog)
        gmap = {0: grades["view"], 1: grades["addtocart"], 2: grades["transaction"]}
        ev = events_tower.assign(w=events_tower["etype"].map(gmap).astype(float))
        agg = ev.groupby(["user_id", "item_id"], sort=False)["w"].sum().reset_index()
        u_codes, u_uniq = pd.factorize(agg["user_id"])
        i_rows = self.table.row_of(agg["item_id"].to_numpy())
        # log-damped weights, normalised by user degree so heavy users do not dominate the factors
        deg = np.bincount(u_codes).astype(float)
        vals = np.log1p(agg["w"].to_numpy()) / np.sqrt(deg[u_codes])
        X = sparse.csr_matrix((vals, (u_codes, i_rows)), shape=(len(u_uniq), len(self.table)))
        n_comp = max(2, min(self.dim, min(X.shape) - 1))
        svd = TruncatedSVD(n_components=n_comp, n_iter=5, random_state=self.seed).fit(X)
        vecs = (svd.components_.T * np.sqrt(svd.singular_values_)).astype(np.float32)
        has_data = np.asarray(X.sum(axis=0)).ravel() > 0
        vecs = _l2(vecs)
        # cold items (no tower-window events): category centroid, else global mean
        cats = self.table.cat_ids
        centroids = {c: vecs[has_data & (cats == c)].mean(axis=0)
                     for c in np.unique(cats[cats >= 0]) if (has_data & (cats == c)).any()}
        global_mean = vecs[has_data].mean(axis=0)
        for r in np.flatnonzero(~has_data):
            vecs[r] = centroids.get(cats[r], global_mean)
        self.item_vecs = _l2(vecs)
        self.dim = n_comp
        return self

    def encode_items(self, item_ids) -> np.ndarray:
        rows = self.table.row_of(item_ids)
        out = np.zeros((len(rows), self.dim), dtype=np.float32)
        ok = rows >= 0
        out[ok] = self.item_vecs[rows[ok]]
        return out

    def encode_users(self, histories: list[np.ndarray]) -> np.ndarray:
        out = np.zeros((len(histories), self.dim), dtype=np.float32)
        for n, hist in enumerate(histories):
            if len(hist) == 0:
                continue
            rows = self.table.row_of(hist)
            rows = rows[rows >= 0]
            if len(rows) == 0:
                continue
            w = self.decay ** np.arange(len(rows) - 1, -1, -1)
            out[n] = (self.item_vecs[rows] * w[:, None]).sum(axis=0)
        return _l2(out)

    def save(self, path: str | Path) -> None:
        save_pickle(self, path)

    @staticmethod
    def load(path: str | Path) -> "SvdEncoder":
        return load_pickle(path)
