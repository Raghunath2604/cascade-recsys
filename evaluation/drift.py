"""Data, feature & embedding drift analysis across chronological windows.

Measures:
  1. Distribution shift (PSI + two-sample KS statistic) between tower -> ranker -> test windows
     for event volume, event mix, user activity, item popularity, price tier & category entropy.
  2. Two-Tower embedding health (L2 norm stability, mean pairwise cosine / anisotropy,
     cold-item vs warm-item norm parity) to detect representation collapse.

Usage:
    python -m evaluation.drift
    python -m src.cli drift
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import pandas as pd
from scipy import stats

from src.data_pipeline import load_processed, split_windows
from src.features import FeatureStore
from src.utils import artifacts_dir, get_logger, load_config, parse_overrides, reports_dir, save_json
from src.vector_index import NumpyIndex, index_path

log = get_logger("drift")


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index (PSI). <0.10 stable | 0.10-0.25 moderate shift | >0.25 major shift."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref, cur = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
    if ref.size < 10 or cur.size < 10:
        return 0.0
    edges = np.unique(np.quantile(ref, np.linspace(0.0, 1.0, bins + 1)))
    if edges.size < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    rp = np.histogram(ref, bins=edges)[0].astype(float)
    cp = np.histogram(cur, bins=edges)[0].astype(float)
    rp = np.maximum(rp / max(rp.sum(), 1.0), 1e-4)
    cp = np.maximum(cp / max(cp.sum(), 1.0), 1e-4)
    return float(np.sum((cp - rp) * np.log(cp / rp)))


def ks_stat(reference: np.ndarray, current: np.ndarray) -> dict[str, float]:
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref, cur = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
    if ref.size < 10 or cur.size < 10:
        return {"statistic": 0.0, "p_value": 1.0}
    res = stats.ks_2samp(ref, cur)
    return {"statistic": float(res.statistic), "p_value": float(res.pvalue)}


def severity(psi_val: float) -> str:
    if psi_val >= 0.25:
        return "major"
    if psi_val >= 0.10:
        return "moderate"
    return "stable"


def _window_stats(ev: pd.DataFrame, catalog: pd.DataFrame) -> dict:
    merged = ev[["item_id", "user_id", "etype"]].merge(
        catalog[["item_id", "category_id", "price_tier"]], on="item_id", how="left"
    )
    user_cnt = ev.groupby("user_id").size().to_numpy(dtype=float)
    item_cnt = ev.groupby("item_id").size().to_numpy(dtype=float)
    cat_probs = merged.loc[merged["category_id"] >= 0, "category_id"].value_counts(normalize=True).to_numpy(dtype=float)
    cat_entropy = float(-np.sum(cat_probs * np.log2(np.maximum(cat_probs, 1e-12)))) if cat_probs.size else 0.0
    etype_share = merged["etype"].value_counts(normalize=True).to_dict()
    return {
        "n_events": int(len(ev)),
        "n_users": int(ev["user_id"].nunique()),
        "n_items": int(ev["item_id"].nunique()),
        "category_entropy_bits": cat_entropy,
        "event_mix": {
            "view": float(etype_share.get(0, 0.0)),
            "addtocart": float(etype_share.get(1, 0.0)),
            "transaction": float(etype_share.get(2, 0.0)),
        },
        "arrays": {
            "user_events_log": np.log1p(user_cnt),
            "item_events_log": np.log1p(item_cnt),
            "price_tier": merged["price_tier"].fillna(0).to_numpy(dtype=float),
        },
    }


def _embedding_health(cfg: dict, seed: int = 42) -> dict:
    art = artifacts_dir(cfg)
    p2 = index_path(cfg, "T2")
    s2 = art / "store_T2.pkl"
    if not p2.exists() or not s2.exists():
        return {"available": False}
    idx = NumpyIndex.load(p2)
    store = FeatureStore.load(s2)
    emb = idx.emb
    norms = np.linalg.norm(emb, axis=1)
    cold = store.is_cold(idx.ids)
    rng = np.random.default_rng(seed)
    n_pairs = min(4000, len(emb))
    a = rng.integers(0, len(emb), n_pairs)
    b = rng.integers(0, len(emb), n_pairs)
    mask = a != b
    cos = np.sum(emb[a[mask]] * emb[b[mask]], axis=1)
    return {
        "available": True,
        "n_vectors": int(len(emb)),
        "dim": int(emb.shape[1]),
        "norm_mean": float(norms.mean()),
        "norm_std": float(norms.std()),
        "cold_item_count": int(cold.sum()),
        "cold_item_share": float(cold.mean()),
        "cold_norm_mean": float(norms[cold].mean()) if cold.any() else float("nan"),
        "warm_norm_mean": float(norms[~cold].mean()) if (~cold).any() else float("nan"),
        "random_pair_cosine_mean": float(cos.mean()),
        "random_pair_cosine_std": float(cos.std()),
        "collapse_warning": bool(abs(float(cos.mean())) > 0.50 or float(cos.std()) < 0.05),
    }


def run_drift(cfg: dict) -> dict:
    events, catalog, split = load_processed(cfg)
    wins = split_windows(events, split)
    stats_by_win = {name: _window_stats(df, catalog) for name, df in wins.items()}
    tower_items = set(wins["tower"]["item_id"].unique().tolist())
    test_items = set(wins["test"]["item_id"].unique().tolist())
    new_item_rate_test = len(test_items - tower_items) / max(len(test_items), 1)
    tower_users = set(wins["tower"]["user_id"].unique().tolist()) | set(wins["ranker"]["user_id"].unique().tolist())
    test_users = set(wins["test"]["user_id"].unique().tolist())
    new_user_rate_test = len(test_users - tower_users) / max(len(test_users), 1)

    comparisons: dict[str, dict] = {}
    for pair_name, ref_k, cur_k in (("tower_vs_ranker", "tower", "ranker"), ("tower_vs_test", "tower", "test")):
        features = {}
        for feat in ("user_events_log", "item_events_log", "price_tier"):
            r_arr = stats_by_win[ref_k]["arrays"][feat]
            c_arr = stats_by_win[cur_k]["arrays"][feat]
            p = psi(r_arr, c_arr)
            ks = ks_stat(r_arr, c_arr)
            features[feat] = {
                "psi": p,
                "severity": severity(p),
                "ks_stat": ks["statistic"],
                "ks_p_value": ks["p_value"],
                "ref_mean": float(np.mean(r_arr)),
                "cur_mean": float(np.mean(c_arr)),
            }
        comparisons[pair_name] = features

    emb_health = _embedding_health(cfg, cfg["seed"])
    windows_summary = {
        name: {k: v for k, v in s.items() if k != "arrays"}
        for name, s in stats_by_win.items()
    }
    report = {
        "windows": windows_summary,
        "new_item_rate_in_test_vs_tower": float(new_item_rate_test),
        "new_user_rate_in_test_vs_pre_T2": float(new_user_rate_test),
        "comparisons": comparisons,
        "embedding_health": emb_health,
    }
    out = reports_dir(cfg)
    save_json(report, out / "drift.json")

    lines = [
        "### Feature, Label & Embedding Drift Report",
        "",
        f"Unseen visitors in test window (vs `< T2`): **{new_user_rate_test * 100:.1f}%**  ",
        f"Items in test window absent from tower training: **{new_item_rate_test * 100:.1f}%**",
        "",
        "| Comparison | Feature | PSI | Status | KS Stat | Ref Mean | Cur Mean |",
        "|---|---|---:|---|---:|---:|---:|",
    ]
    for cname, feats in comparisons.items():
        for fname, m in feats.items():
            lines.append(
                f"| {cname} | `{fname}` | {m['psi']:.4f} | {m['severity']} | {m['ks_stat']:.4f} | "
                f"{m['ref_mean']:.3f} | {m['cur_mean']:.3f} |"
            )
    if emb_health.get("available"):
        lines += [
            "",
            "#### Two-Tower Embedding Health (`index_T2.npz`)",
            f"- Vectors: `{emb_health['n_vectors']}` × `{emb_health['dim']}-d` | "
            f"L2 norm mean `{emb_health['norm_mean']:.4f}` (std `{emb_health['norm_std']:.6f}`)",
            f"- Random-pair cosine mean `{emb_health['random_pair_cosine_mean']:.4f}` "
            f"(std `{emb_health['random_pair_cosine_std']:.4f}`) | "
            f"Collapse warning: `{emb_health['collapse_warning']}`",
            f"- Cold items (≤5 events): `{emb_health['cold_item_count']}` "
            f"(`{emb_health['cold_item_share'] * 100:.1f}%`)",
        ]
    (out / "drift.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("\n%s", "\n".join(lines))
    return report


def _finite_or_none(v: float) -> float | None:
    return None if (isinstance(v, float) and (math.isnan(v) or math.isinf(v))) else v


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    a = ap.parse_args()
    run_drift(load_config(a.config, parse_overrides(a.overrides)))


if __name__ == "__main__":
    main()
