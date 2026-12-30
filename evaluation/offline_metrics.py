"""Offline ranking metrics: Recall@K, NDCG@K, MRR@K plus beyond-accuracy and cold-start segments.

Relevance is binary (any positive interaction in the held-out test window on an item the user had not
touched before the cutoff). Metrics are macro-averaged over users that have >=1 positive.
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np


def recall_at_k(ranked: Iterable[int], rel: set | dict, k: int) -> float:
    if not rel:
        return 0.0
    top = list(ranked)[:k]
    return sum(1 for i in top if i in rel) / len(rel)


def ndcg_at_k(ranked: Iterable[int], rel: set | dict, k: int) -> float:
    if not rel:
        return 0.0
    top = list(ranked)[:k]
    dcg = sum(1.0 / math.log2(r + 2) for r, i in enumerate(top) if i in rel)
    idcg = sum(1.0 / math.log2(r + 2) for r in range(min(len(rel), k)))
    return dcg / idcg if idcg > 0 else 0.0


def mrr_at_k(ranked: Iterable[int], rel: set | dict, k: int) -> float:
    for r, i in enumerate(list(ranked)[:k]):
        if i in rel:
            return 1.0 / (r + 1)
    return 0.0


def catalog_coverage(lists: Iterable[Iterable[int]], n_catalog: int) -> float:
    seen: set[int] = set()
    for lst in lists:
        seen.update(int(i) for i in lst)
    return len(seen) / max(n_catalog, 1)


def list_diversity(cats: np.ndarray) -> float:
    """1 - fraction of item pairs in the list sharing a (known) category."""
    n = len(cats)
    if n < 2:
        return 0.0
    same = sum(1 for a in range(n) for b in range(a + 1, n) if cats[a] >= 0 and cats[a] == cats[b])
    return 1.0 - same / (n * (n - 1) / 2)


def evaluate_lists(lists: dict[int, np.ndarray], positives: dict[int, dict[int, int]], store, cfg: dict,
                   ks: tuple[int, ...] = (10, 50, 100)) -> dict:
    """lists: user -> ranked item ids (best first)."""
    users = [u for u in lists if positives.get(u)]
    if not users:
        return {"n_users": 0}
    out: dict = {"n_users": len(users)}
    for k in ks:
        out[f"recall@{k}"] = float(np.mean([recall_at_k(lists[u], positives[u], k) for u in users]))
    out["ndcg@10"] = float(np.mean([ndcg_at_k(lists[u], positives[u], 10) for u in users]))
    out["mrr@10"] = float(np.mean([mrr_at_k(lists[u], positives[u], 10) for u in users]))
    out["hit_rate@10"] = float(np.mean([1.0 if any(i in positives[u] for i in lists[u][:10]) else 0.0 for u in users]))

    top10 = {u: np.asarray(lists[u][:10]) for u in users}
    out["coverage@10"] = catalog_coverage(top10.values(), len(store.catalog_items()))
    out["diversity@10"] = float(np.mean([list_diversity(store.categories(top10[u])) for u in users]))
    cnt = store.item_mat[:, 0]
    pop = (cnt + 1) / (cnt.sum() + len(cnt))
    nov = []
    for u in users:
        rows = store.item_rows(top10[u])
        p = np.where(rows >= 0, pop[np.maximum(rows, 0)], 1.0 / (cnt.sum() + len(cnt)))
        nov.append(float(np.mean(-np.log2(p))))
    out["novelty@10"] = float(np.mean(nov))

    cold_flags = {u: store.is_cold(top10[u]) for u in users}
    out["cold_item_share@10"] = float(np.mean([cf.mean() for cf in cold_flags.values()]))
    cold_pos = cold_hit = 0
    for u in users:
        cp = [i for i in positives[u] if store.is_cold(np.array([i]))[0]]
        cold_pos += len(cp)
        cold_hit += sum(1 for i in cp if i in set(top10[u].tolist()))
    out["cold_item_recall@10"] = cold_hit / cold_pos if cold_pos else float("nan")

    hist_len = {u: len(store.history(u, cfg["data"]["history_len"])) for u in users}
    cut = cfg["evaluation"]["cold_user_max_history"]
    for name, sel in (("cold_users", [u for u in users if hist_len[u] <= cut]),
                      ("warm_users", [u for u in users if hist_len[u] > cut])):
        out[f"ndcg@10[{name}]"] = float(np.mean([ndcg_at_k(lists[u], positives[u], 10) for u in sel])) if sel else float("nan")
        out[f"n[{name}]"] = len(sel)
    return out


def to_markdown_table(rows: dict[str, dict], cols: list[str], digits: int = 4) -> str:
    head = "| Policy | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols) + "\n"
    body = ""
    for name, m in rows.items():
        cells = []
        for c in cols:
            v = m.get(c)
            cells.append("-" if v is None or (isinstance(v, float) and math.isnan(v)) else
                         (f"{v:.{digits}f}" if isinstance(v, float) else str(v)))
        body += f"| {name} | " + " | ".join(cells) + " |\n"
    return head + body
