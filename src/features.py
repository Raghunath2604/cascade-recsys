"""Point-in-time feature store + shared catalog table.

Every statistic is computed ONLY from events with ts < cutoff. The same `pair_features`
code path is used for ranker training and online serving, so there is no train/serve skew.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import DAY_MS, load_pickle, save_pickle

ITEM_FEATURES = ["i_cnt_all", "i_cnt_7d", "i_cnt_1d", "i_cart_rate", "i_buy_rate", "i_age_days",
                 "i_days_since_last", "i_price_tier", "i_log_price", "i_cat_pop_7d"]
USER_FEATURES = ["u_n_events", "u_n_buy", "u_recency_days", "u_mean_price_tier", "u_n_distinct"]
PAIR_FEATURES = ["p_ret_score", "p_ret_rank", "p_cat_affinity", "p_price_gap", "p_cat_match_last"]
FEATURE_NAMES = ITEM_FEATURES + USER_FEATURES + PAIR_FEATURES
_N_ITEM, _N_USER = len(ITEM_FEATURES), len(USER_FEATURES)
_COL = {name: i for i, name in enumerate(FEATURE_NAMES)}


def _sorted_lookup(sorted_ids: np.ndarray, item_ids) -> np.ndarray:
    """Thread-safe, lock-free O(log N) lookup returning 0-based row indices (-1 if missing)."""
    arr = np.asarray(item_ids, dtype=np.int64)
    if sorted_ids.size == 0 or arr.size == 0:
        return np.full(arr.shape, -1, dtype=np.int64)
    pos = np.searchsorted(sorted_ids, arr)
    clamped = np.minimum(pos, sorted_ids.size - 1)
    ok = (pos < sorted_ids.size) & (sorted_ids[clamped] == arr)
    return np.where(ok, pos, -1)


# ----------------------------------------------------------------------------- catalog table
@dataclass
class CatalogTable:
    """Sorted catalog arrays with thread-safe O(log N) item_id -> row lookup (row is 0-based, -1 if unknown)."""

    item_ids: np.ndarray
    cat_ids: np.ndarray
    price_tier: np.ndarray
    price: np.ndarray

    def __post_init__(self) -> None:
        self.item_ids = np.asarray(self.item_ids, dtype=np.int64)
        self._index = pd.Index(self.item_ids)

    @classmethod
    def from_df(cls, catalog: pd.DataFrame) -> "CatalogTable":
        c = catalog.sort_values("item_id")
        return cls(c["item_id"].to_numpy(np.int64), c["category_id"].to_numpy(np.int64),
                   c["price_tier"].to_numpy(np.int16), c["price"].to_numpy(np.float64))

    def row_of(self, item_ids) -> np.ndarray:
        return _sorted_lookup(self.item_ids, item_ids)

    def categories(self, item_ids) -> np.ndarray:
        rows = self.row_of(item_ids)
        out = np.full(len(rows), -1, dtype=np.int64)
        ok = rows >= 0
        out[ok] = self.cat_ids[rows[ok]]
        return out

    def __len__(self) -> int:
        return len(self.item_ids)


def dedup_consecutive(arr: np.ndarray) -> np.ndarray:
    if len(arr) < 2:
        return arr
    return arr[np.r_[True, arr[1:] != arr[:-1]]]


# ----------------------------------------------------------------------------- feature store
class FeatureStore:
    def __init__(self) -> None:
        self.cutoff: int = 0
        self.cold_max: int = 5
        self.table: CatalogTable | None = None
        self.item_index: pd.Index = pd.Index([])
        self.item_mat: np.ndarray = np.zeros((0, _N_ITEM), dtype=np.float32)
        self.pop_order: np.ndarray = np.zeros(0, dtype=np.int64)
        self.user_index: dict[int, int] = {}
        self.user_mat: np.ndarray = np.zeros((0, _N_USER), dtype=np.float32)
        self.recent: dict[int, np.ndarray] = {}
        self.seen: dict[int, np.ndarray] = {}
        self.affinity_len: int = 50

    # -- build ---------------------------------------------------------------------------
    @classmethod
    def build(cls, events: pd.DataFrame, catalog: pd.DataFrame, cutoff: int, cfg: dict) -> "FeatureStore":
        fs = cls()
        fcfg = cfg["features"]
        fs.cutoff, fs.cold_max, fs.affinity_len = int(cutoff), int(fcfg["cold_item_max_events"]), int(fcfg["affinity_len"])
        fs.table = CatalogTable.from_df(catalog)
        ev = events.loc[events["ts"].to_numpy() < cutoff]
        if len(ev) == 0:
            raise ValueError("No events before cutoff")
        fs._build_items(ev)
        fs._build_users(ev, int(fcfg["recent_events"]))
        return fs

    def _build_items(self, ev: pd.DataFrame) -> None:
        cut, tab = self.cutoff, self.table
        g = ev.groupby("item_id")
        cnt_all = g.size()
        ids = cnt_all.index.to_numpy(np.int64)
        first, last = g["ts"].min().reindex(ids), g["ts"].max().reindex(ids)
        by_type = ev.groupby(["item_id", "etype"]).size().unstack(fill_value=0).reindex(index=ids, columns=[0, 1, 2], fill_value=0)
        c7 = ev.loc[ev["ts"].to_numpy() >= cut - 7 * DAY_MS].groupby("item_id").size().reindex(ids, fill_value=0)
        c1 = ev.loc[ev["ts"].to_numpy() >= cut - DAY_MS].groupby("item_id").size().reindex(ids, fill_value=0)
        views, carts, buys = by_type[0].to_numpy(float), by_type[1].to_numpy(float), by_type[2].to_numpy(float)
        g_cart, g_buy = carts.sum() / max(views.sum(), 1.0), buys.sum() / max(views.sum(), 1.0)
        k = 10.0
        rows = tab.row_of(ids)
        tier = np.where(rows >= 0, tab.price_tier[np.maximum(rows, 0)], 0).astype(np.float32)
        price = np.where(rows >= 0, tab.price[np.maximum(rows, 0)], np.nan)
        cats = tab.categories(ids)
        cat_sum = pd.Series(c7.to_numpy(float)).groupby(cats).transform("sum").to_numpy()
        mat = np.zeros((len(ids), _N_ITEM), dtype=np.float32)
        mat[:, 0] = cnt_all.to_numpy()
        mat[:, 1] = c7.to_numpy()
        mat[:, 2] = c1.to_numpy()
        mat[:, 3] = (carts + k * g_cart) / (views + k)
        mat[:, 4] = (buys + k * g_buy) / (views + k)
        mat[:, 5] = np.clip((cut - first.to_numpy()) / DAY_MS, 0, 400)
        mat[:, 6] = np.clip((cut - last.to_numpy()) / DAY_MS, 0, 400)
        mat[:, 7] = tier
        mat[:, 8] = np.where(tier > 0, np.log1p(np.nan_to_num(price, nan=0.0)), np.nan)
        mat[:, 9] = cat_sum / max(float(c7.sum()), 1.0)
        self.item_index = pd.Index(ids)
        self.item_mat = mat
        pop = mat[:, 1] + 0.01 * mat[:, 0]
        self.pop_order = ids[np.argsort(-pop, kind="stable")]

    def _build_users(self, ev: pd.DataFrame, keep_recent: int) -> None:
        cut, tab = self.cutoff, self.table
        evs = ev.sort_values(["user_id", "ts"], kind="stable")
        u_arr, i_arr = evs["user_id"].to_numpy(), evs["item_id"].to_numpy()
        starts = np.r_[0, np.flatnonzero(np.diff(u_arr)) + 1]
        ends = np.r_[starts[1:], len(u_arr)]
        uids = u_arr[starts]
        tiers = np.where(tab.row_of(i_arr) >= 0, tab.price_tier[np.maximum(tab.row_of(i_arr), 0)], 0).astype(np.float32)
        ts_arr, et_arr = evs["ts"].to_numpy(), evs["etype"].to_numpy()
        mat = np.zeros((len(uids), _N_USER), dtype=np.float32)
        for n, (s, e, uid) in enumerate(zip(starts, ends, uids)):
            items = i_arr[s:e]
            self.recent[int(uid)] = items[max(0, (e - s) - keep_recent):]
            self.seen[int(uid)] = np.unique(items)
            t = tiers[s:e]
            tk = t[t > 0]
            mat[n, 0] = e - s
            mat[n, 1] = (et_arr[s:e] == 2).sum()
            mat[n, 2] = (cut - ts_arr[e - 1]) / DAY_MS
            mat[n, 3] = tk.mean() if len(tk) else np.nan
            mat[n, 4] = len(self.seen[int(uid)])
        self.user_index = {int(u): n for n, u in enumerate(uids)}
        self.user_mat = mat

    # -- lookups ---------------------------------------------------------------------------
    def has_user(self, uid: int) -> bool:
        return int(uid) in self.user_index

    def seen_items(self, uid: int) -> np.ndarray:
        return self.seen.get(int(uid), np.zeros(0, dtype=np.int64))

    def history(self, uid: int, n: int) -> np.ndarray:
        rec = self.recent.get(int(uid))
        if rec is None:
            return np.zeros(0, dtype=np.int64)
        return dedup_consecutive(rec)[-n:]

    def item_rows(self, item_ids) -> np.ndarray:
        return _sorted_lookup(self.item_index.to_numpy(dtype=np.int64), item_ids)

    def categories(self, item_ids) -> np.ndarray:
        return self.table.categories(item_ids)

    def is_cold(self, item_ids) -> np.ndarray:
        rows = self.item_rows(item_ids)
        cnt = np.where(rows >= 0, self.item_mat[np.maximum(rows, 0), 0], 0)
        return cnt <= self.cold_max

    def catalog_items(self) -> np.ndarray:
        return self.item_index.to_numpy()

    # -- pair features (single code path for train and serve) -----------------------------------
    def pair_features(self, uid: int, cand_ids: np.ndarray, ret_scores: np.ndarray) -> np.ndarray:
        n = len(cand_ids)
        out = np.full((n, len(FEATURE_NAMES)), np.nan, dtype=np.float32)
        rows = self.item_rows(cand_ids)
        ok = rows >= 0
        out[ok, :_N_ITEM] = self.item_mat[rows[ok]]
        ui = self.user_index.get(int(uid))
        if ui is not None:
            out[:, _N_ITEM:_N_ITEM + _N_USER] = self.user_mat[ui]
        out[:, _COL["p_ret_score"]] = ret_scores
        out[:, _COL["p_ret_rank"]] = np.arange(n)
        cand_cats = self.categories(cand_ids)
        rec = self.recent.get(int(uid))
        if rec is not None and len(rec):
            rec_cats = self.categories(rec[-self.affinity_len:])
            valid = rec_cats[rec_cats >= 0]
            if len(valid):
                out[:, _COL["p_cat_affinity"]] = (cand_cats[:, None] == valid[None, :]).mean(axis=1)
            else:
                out[:, _COL["p_cat_affinity"]] = 0.0
            last_cat = rec_cats[-1]
            out[:, _COL["p_cat_match_last"]] = ((cand_cats == last_cat) & (last_cat >= 0)).astype(np.float32)
        mean_tier = out[:, _N_ITEM + 3]
        cand_tier = out[:, 7]
        gap = np.abs(cand_tier - mean_tier)
        gap[(cand_tier <= 0) | np.isnan(mean_tier)] = np.nan
        out[:, _COL["p_price_gap"]] = gap
        return out

    # -- persistence -----------------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        save_pickle(self, path)

    @staticmethod
    def load(path: str | Path) -> "FeatureStore":
        return load_pickle(path)


# ----------------------------------------------------------------------------- labels / positives
def positives_by_user(events_window: pd.DataFrame, grades: dict, store: FeatureStore | None = None,
                      exclude_seen: bool = True) -> dict[int, dict[int, int]]:
    """{user: {item: grade}} from a (future) window; items seen before the store cutoff are dropped."""
    gmap = {0: grades["view"], 1: grades["addtocart"], 2: grades["transaction"]}
    ev = events_window.assign(grade=events_window["etype"].map(gmap))
    agg = ev.groupby(["user_id", "item_id"], sort=False)["grade"].max().reset_index()
    out: dict[int, dict[int, int]] = {}
    for uid, items, gr in zip(agg["user_id"].to_numpy(), agg["item_id"].to_numpy(), agg["grade"].to_numpy()):
        out.setdefault(int(uid), {})[int(items)] = int(gr)
    if store is not None and exclude_seen:
        for uid in list(out):
            seen = set(store.seen_items(uid).tolist())
            if seen:
                out[uid] = {i: g for i, g in out[uid].items() if i not in seen}
            if not out[uid]:
                del out[uid]
    return out
