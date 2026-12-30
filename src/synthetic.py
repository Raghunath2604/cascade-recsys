"""Synthetic e-commerce event generator that mimics the RetailRocket schema.

Used for unit tests, CI smoke tests and quick demos. It has learnable structure
(sparse category taste per user, Zipf popularity, a share of items that appear late
so cold-start is actually exercised) but it is NOT a substitute for real data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .utils import DAY_MS

T0_MS = 1_430_000_000_000


def generate_synthetic(
    n_users: int = 4000,
    n_items: int = 3000,
    n_categories: int = 30,
    days: int = 60,
    new_item_frac: float = 0.25,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (events, item_attrs). events: ts,user_id,item_id,etype ; attrs: item_id,category_id,price."""
    rng = np.random.default_rng(seed)
    cat_w = rng.dirichlet(np.ones(n_categories) * 2.0)
    item_cat = rng.choice(n_categories, size=n_items, p=cat_w)
    item_price = np.exp(rng.normal(3.5, 0.8, n_items) + 0.05 * item_cat)
    ranks = rng.permutation(n_items)
    item_pop = 1.0 / (ranks + 5.0) ** 0.9
    birth = np.zeros(n_items)
    is_new = rng.random(n_items) < new_item_frac
    birth[is_new] = rng.uniform(0.25 * days, 0.95 * days, is_new.sum())
    cat_items = [np.flatnonzero(item_cat == c) for c in range(n_categories)]
    all_items = np.arange(n_items)
    user_pref = rng.dirichlet(np.full(n_categories, 0.12), size=n_users)
    activity = rng.lognormal(0.0, 0.7, n_users)

    def draw_item(cat: int | None, day: float) -> int:
        pool = all_items if cat is None else cat_items[cat]
        cands = pool[birth[pool] <= day]
        if len(cands) == 0:
            cands = all_items[birth <= day]
        w = item_pop[cands] * np.where(day - birth[cands] < 7, 3.0, 1.0)
        return int(rng.choice(cands, p=w / w.sum()))

    ts_l, user_l, item_l, et_l = [], [], [], []
    for u in range(n_users):
        n_sess = max(1, int(rng.poisson(5 * activity[u])))
        for day in np.sort(rng.uniform(0, days, n_sess)):
            t = T0_MS + day * DAY_MS
            cat: int | None = None
            for j in range(1 + int(rng.poisson(2.5))):
                if j == 0 or rng.random() > 0.6:
                    cat = int(rng.choice(n_categories, p=user_pref[u])) if rng.random() < 0.8 else None
                item = draw_item(cat, day)
                t_i = int(t + j * 30_000)
                ts_l.append(t_i)
                user_l.append(1_000_000 + u)
                item_l.append(100_000 + item)
                et_l.append(0)
                if rng.random() < 0.06:
                    ts_l.append(t_i + 20_000)
                    user_l.append(1_000_000 + u)
                    item_l.append(100_000 + item)
                    et_l.append(1)
                    if rng.random() < 0.4:
                        ts_l.append(t_i + 60_000)
                        user_l.append(1_000_000 + u)
                        item_l.append(100_000 + item)
                        et_l.append(2)
    events = pd.DataFrame(
        {"ts": np.array(ts_l, dtype="int64"), "user_id": np.array(user_l, dtype="int64"),
         "item_id": np.array(item_l, dtype="int64"), "etype": np.array(et_l, dtype="int8")}
    )
    events = events.sort_values(["ts", "user_id", "item_id"], kind="stable").reset_index(drop=True)
    attrs = pd.DataFrame(
        {"item_id": 100_000 + np.arange(n_items, dtype="int64"),
         "category_id": 1000 + item_cat.astype("int64"), "price": item_price}
    )
    return events, attrs
