"""Command line: python -m interfex <demo|validate|report|peeking|analyze|make-data>."""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pandas as pd

from . import __version__
from .analysis import analyze_experiment, monitor
from .design import Design
from .report import headlines, write_report
from .sequential import peeking_study
from .simulate import MarketplaceWorld, NetworkWorld
from .validation import cluster_quality_sweep, run_validation


def _run_all(R: int, seed: int, peek_R: int):
    t0 = time.time()
    val = run_validation(R=R, seed=seed)
    sweep = cluster_quality_sweep(R=max(R // 2, 30), seed=seed)
    peek = peeking_study(R=peek_R, looks=10, seed=seed)
    return val, sweep, peek, time.time() - t0


def make_data(kind: str, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    if kind == "marketplace":
        w = MarketplaceWorld.make(seed=seed)
        t = Design("cluster", w.labels).assign(w.n, rng)
        return pd.DataFrame({"arm": t, "y": w.outcomes(t, rng), "x": w.pre_covariate(rng), "segment": w.labels})
    w = NetworkWorld.make(seed=seed)
    t = Design("cluster", w.labels).assign(w.n, rng)
    return pd.DataFrame({"arm": t, "y": w.outcomes(t, rng), "x": w.pre_covariate(rng), "community": w.labels})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="interfex", description=__doc__)
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo", help="quick end-to-end run (about 20 s)")
    for name in ("validate", "report"):
        p = sub.add_parser(name)
        p.add_argument("--replicates", type=int, default=300); p.add_argument("--seed", type=int, default=0); p.add_argument("--out", default="reports")
    p = sub.add_parser("peeking"); p.add_argument("--looks", type=int, default=10); p.add_argument("--replicates", type=int, default=4000)
    p = sub.add_parser("make-data"); p.add_argument("out"); p.add_argument("--kind", choices=["network", "marketplace"], default="network"); p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("analyze")
    p.add_argument("csv"); p.add_argument("--arm", default="arm"); p.add_argument("--outcome", default="y"); p.add_argument("--covariate"); p.add_argument("--cluster")
    p.add_argument("--randomized-by", choices=["unit", "cluster"], default="unit"); p.add_argument("--monitor", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "demo":
        val, sweep, peek, dt = _run_all(60, 0, 1500)
        print(f"interfex demo ({dt:.0f}s). Headlines:\n")
        for h in headlines(val, peek, sweep):
            print("*", h, "\n")
        return 0
    if a.cmd in ("validate", "report"):
        val, sweep, peek, dt = _run_all(a.replicates, a.seed, 4000)
        print(f"done in {dt:.0f}s ->", write_report(val, peek, sweep, a.out, plots=True))
        for h in headlines(val, peek, sweep):
            print("*", h)
        return 0
    if a.cmd == "peeking":
        r = peeking_study(R=a.replicates, looks=a.looks)
        for eff, res in r["effects"].items():
            print(f"true effect {eff}")
            for k, v in res.items():
                if not k.startswith("_"):
                    print(f"  {k:24s} rejects {v['reject_rate']:.3f}   sample used {v['mean_sample_fraction']:.2f}")
        return 0
    if a.cmd == "make-data":
        make_data(a.kind, a.seed).to_csv(a.out, index=False)
        print("wrote", a.out)
        return 0
    if a.cmd == "analyze":
        df = pd.read_csv(a.csv)
        r = analyze_experiment(df, a.arm, a.outcome, a.covariate, a.cluster, a.randomized_by)
        print(r["markdown"])
        if a.monitor:
            print(monitor(df, a.arm, a.outcome, a.covariate).round(4).to_string(index=False))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
