"""Click simulator used for A/B experiments and ablations.

Ground truth comes from HELD-OUT test-window behaviour, which none of our models were trained on,
so the evaluated policy cannot grade its own homework:

    P(click | user, item, position) = examination(position) * relevance(user, item)
    relevance = rel_prob[grade]            if the user really interacted with the item in the test window
              = category_match_prob        elif the item's category matches one the user engaged with
              = background_prob           otherwise
    examination(position) = 1 / log2(position + 2)        (position bias)

The absolute CTR it produces is a modelling choice: use it to compare policies, not to forecast CTR.
"""
from __future__ import annotations

import numpy as np

from .features import FeatureStore


class ReplayClickModel:
    def __init__(self, positives: dict[int, dict[int, int]], store: FeatureStore, cfg: dict) -> None:
        sim = cfg["simulator"]
        self.rel = {int(k): float(v) for k, v in sim["rel_prob"].items()}
        self.p_cat, self.p_bg = float(sim["category_match_prob"]), float(sim["background_prob"])
        self.positives = positives
        self.store = store
        self.user_cats: dict[int, set[int]] = {}
        for u, items in positives.items():
            cats = store.categories(np.fromiter(items.keys(), dtype=np.int64))
            self.user_cats[u] = {int(c) for c in cats if c >= 0}

    @staticmethod
    def examination(pos: int) -> float:
        return 1.0 / np.log2(pos + 2.0)

    def relevance(self, uid: int, items: np.ndarray) -> np.ndarray:
        pos = self.positives.get(uid, {})
        cats = self.store.categories(items)
        ucats = self.user_cats.get(uid, set())
        out = np.full(len(items), self.p_bg)
        for n, (i, c) in enumerate(zip(items, cats)):
            g = pos.get(int(i))
            if g is not None:
                out[n] = self.rel[g]
            elif c in ucats:
                out[n] = self.p_cat
        return out

    def click_probs(self, uid: int, items: np.ndarray) -> np.ndarray:
        exam = 1.0 / np.log2(np.arange(len(items)) + 2.0)
        return exam * self.relevance(uid, np.asarray(items, dtype=np.int64))

    def sample_clicks(self, uid: int, items: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return rng.random(len(items)) < self.click_probs(uid, items)


def run_policy(policy_fn, users, click_model: ReplayClickModel, sessions: int, k: int, rng: np.random.Generator,
               on_click=None, on_shown=None) -> dict:
    """Simulate `sessions` rounds for every user. policy_fn(uid, k) -> list of item ids (best first).

    Returns per-user clicks/impressions and the first-session slates (for offline metrics).
    """
    clicks = {u: 0 for u in users}
    imps = {u: 0 for u in users}
    first: dict[int, np.ndarray] = {}
    for s in range(sessions):
        order = rng.permutation(len(users))
        for ix in order:
            u = users[ix]
            items = np.asarray(policy_fn(u, k), dtype=np.int64)
            if len(items) == 0:
                continue
            hit = click_model.sample_clicks(u, items, rng)
            clicks[u] += int(hit.sum())
            imps[u] += len(items)
            if s == 0:
                first[u] = items
            if on_shown is not None:
                on_shown(u, items)
            if on_click is not None:
                for it, h in zip(items, hit):
                    if h:
                        on_click(u, int(it))
    return {"clicks": clicks, "impressions": imps, "first_slates": first}
