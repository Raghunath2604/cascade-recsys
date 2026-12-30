"""Monte Carlo validation harness: every design x estimator is scored against the KNOWN global effect."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import estimators as E
from .design import Design
from .graph import edge_cut_fraction, label_propagation, purity
from .simulate import MarketplaceWorld, NetworkWorld


def _estimators(design: Design, world) -> dict:
    ests = {"difference in means": lambda y, t, x: E.diff_in_means(y, t), "CUPED": lambda y, t, x: E.cuped(y, t, x)}
    if design.randomises_clusters:
        ests["cluster-level ratio"] = lambda y, t, x: E.cluster_ratio(y, t, design.labels)
        ests["cluster-level ratio + CUPED"] = lambda y, t, x: E.cluster_cuped(y, t, x, design.labels)
    elif isinstance(world, NetworkWorld):
        share = float((world.deg > 0).mean())
        ests["exposure regression"] = lambda y, t, x: E.exposure_regression(y, t, world.exposure(t), share)
    return ests


def run_cell(world, design: Design, R: int, rng: np.random.Generator) -> list[dict]:
    truth = world.global_effect()
    ests = _estimators(design, world)
    store = {k: [] for k in ests}
    for _ in range(R):
        t = design.assign(world.n, rng)
        y, x = world.outcomes(t, rng), world.pre_covariate(rng)
        for k, f in ests.items():
            store[k].append(f(y, t, x))
    rows = []
    for k, lst in store.items():
        est = np.array([e.est for e in lst])
        rows.append({"estimator": k, "truth": truth, "mean_estimate": float(est.mean()), "bias": float(est.mean() - truth),
                     "rmse": float(np.sqrt(np.mean((est - truth) ** 2))), "sd_estimate": float(est.std(ddof=1)),
                     "mean_se": float(np.mean([e.se for e in lst])), "coverage": float(np.mean([e.covers(truth) for e in lst])),
                     "reject_h0": float(np.mean([e.p < 0.05 for e in lst]))})
    return rows


def run_validation(R: int = 300, seed: int = 0, n_network: int = 3000, n_market: int = 4000) -> dict:
    rng = np.random.default_rng(seed)
    cells, info = [], {}

    def add(scenario, world, design_name, design):
        for r in run_cell(world, design, R, rng):
            cells.append({"scenario": scenario, "design": design_name, **r})

    for name, gamma in (("S0 network, no spillover", 0.0), ("S1 network, positive spillover", 0.4)):
        w = NetworkWorld.make(n=n_network, seed=seed, gamma=gamma)
        info[name] = {"global_effect": w.global_effect(), "direct_effect": w.tau, "spillover": gamma, "units": w.n, "mean_degree": float(w.deg.mean()),
                      "oracle_edge_cut": edge_cut_fraction(w.A, w.labels), "oracle_clusters": int(w.labels.max() + 1)}
        add(name, w, "unit-level", Design("unit"))
        add(name, w, "cluster (oracle communities)", Design("cluster", w.labels))
        if gamma > 0:
            lp = label_propagation(w.A, np.random.default_rng(seed))
            info[name].update({"lp_clusters": int(lp.max() + 1), "lp_edge_cut": edge_cut_fraction(w.A, lp), "lp_purity": purity(lp, w.labels)})
            add(name, w, "cluster (label propagation)", Design("cluster", lp))
    for name, ratio in (("S2 marketplace, scarce supply", 1.0), ("S3 marketplace, abundant supply", 1.5)):
        w = MarketplaceWorld.make(n=n_market, seed=seed, supply_ratio=ratio)
        info[name] = {"global_effect": w.global_effect(), "lift": w.lift, "supply_ratio": ratio, "units": w.n, "segments": int(w.labels.max() + 1),
                      "mean_outcome_control": float(w._sales(np.zeros(w.n)).mean())}
        add(name, w, "unit-level", Design("unit"))
        add(name, w, "cluster (segments)", Design("cluster", w.labels))
    return {"replicates": R, "seed": seed, "cells": cells, "worlds": info}


def cells_frame(res: dict) -> pd.DataFrame:
    return pd.DataFrame(res["cells"])


def cluster_quality_sweep(p_outs=(0.0005, 0.0015, 0.003, 0.005, 0.008, 0.015), R: int = 150, seed: int = 0, n: int = 3000) -> list[dict]:
    """How much spillover bias does cluster randomisation remove as the communities get fuzzier?

    The bias of the cluster-level estimator shrinks only as far as the clusters contain the interference, so it is
    reported against the share of edges that cross clusters (the 'edge cut'). Clusters are found by label
    propagation; when the graph has no community structure left the method says so (viable = False).
    """
    rows = []
    for k, p_out in enumerate(p_outs):
        w = NetworkWorld.make(n=n, seed=seed + k, p_out=p_out, gamma=0.4)
        lp = label_propagation(w.A, np.random.default_rng(seed + k))
        row = {"p_out": p_out, "edge_cut": edge_cut_fraction(w.A, lp), "clusters": int(lp.max() + 1), "purity": float(purity(lp, w.labels)),
               "truth": w.global_effect(), "viable": int(lp.max() + 1) >= 4}
        rng = np.random.default_rng(seed + 100 + k)
        unit = run_cell(w, Design("unit"), R, rng)[0]
        row.update({"unit_bias": unit["bias"], "unit_rmse": unit["rmse"]})
        if row["viable"]:
            clu = [r for r in run_cell(w, Design("cluster", lp), R, rng) if r["estimator"] == "cluster-level ratio + CUPED"][0]
            row.update({"cluster_bias": clu["bias"], "cluster_rmse": clu["rmse"], "cluster_coverage": clu["coverage"]})
        rows.append(row)
    return rows
