"""Turn validation, sweep and peeking results into Markdown + JSON + figures. Every number comes from the run."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .validation import cells_frame


def _table(df: pd.DataFrame, cols: list[str], names: list[str], digits: int = 3) -> str:
    head = "| " + " | ".join(names) + " |\n|" + "---|" * len(names) + "\n"
    body = ""
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append("-" if (isinstance(v, float) and v != v) else (f"{v:.{digits}f}" if isinstance(v, float) else str(v)))
        body += "| " + " | ".join(cells) + " |\n"
    return head + body


def headlines(val: dict, peek: dict, sweep: list[dict]) -> list[str]:
    df = cells_frame(val)
    g = lambda sc, d, e: df[(df.scenario.str.startswith(sc)) & (df.design == d) & (df.estimator == e)].iloc[0]
    s1u, s1c = g("S1", "unit-level", "difference in means"), g("S1", "cluster (oracle communities)", "cluster-level ratio")
    s2u, s2c = g("S2", "unit-level", "difference in means"), g("S2", "cluster (segments)", "cluster-level ratio")
    s3u = g("S3", "unit-level", "difference in means")
    s0u, s0c = g("S0", "unit-level", "difference in means"), g("S0", "cluster (oracle communities)", "cluster-level ratio")
    s0cc = g("S0", "cluster (oracle communities)", "cluster-level ratio + CUPED")
    s0bad = g("S0", "cluster (oracle communities)", "difference in means")
    e0 = peek["effects"]["0.0"]
    obf = e0["O'Brien-Fleming"]["reject_rate"]
    out = [
        f"With positive spillover the unit-level A/B test estimates {s1u.mean_estimate:+.2f} against a true global effect of {s1u.truth:+.2f}, "
        f"covers the truth {s1u.coverage:.0%} of the time and still rejects {s1u.reject_h0:.0%} of the time: confidently wrong. "
        f"Cluster randomisation moves the estimate to {s1c.mean_estimate:+.2f} (bias {s1c.bias:+.2f}).",
        f"In a supply-constrained marketplace the true global effect is {s2u.truth:+.2f}, yet the unit-level test finds {s2u.mean_estimate:+.2f} and rejects {s2u.reject_h0:.0%} of the time. "
        f"Randomising whole segments gives {s2c.mean_estimate:+.3f} with {s2c.reject_h0:.1%} false positives.",
        f"The engine does not cry wolf: with abundant supply (no interference) the unit-level test is unbiased (bias {s3u.bias:+.3f}).",
        f"Cluster randomisation is expensive: the SD of the estimate is {s0c.sd_estimate:.3f} against {s0u.sd_estimate:.3f} for unit-level randomisation; "
        f"CUPED brings it to {s0cc.sd_estimate:.3f} because the pre-period covariate absorbs the cluster effect.",
        f"A unit-level test run on cluster-randomised data has coverage of only {s0bad.coverage:.0%} (nominal 95%); the cluster-level estimator has {s0c.coverage:.0%}.",
        f"Peeking {peek['looks']} times at a fixed-horizon test gives a false-positive rate of {e0['naive peeking']['reject_rate']:.1%}; "
        f"O'Brien-Fleming {obf:.1%}, Pocock {e0['Pocock']['reject_rate']:.1%}, mSPRT {e0['mSPRT (always valid)']['reject_rate']:.1%}.",
    ]
    ok = [r for r in sweep if r["viable"]]
    if ok:
        out.append(f"The benefit of clustering depends on cluster quality: bias falls from {ok[0]['unit_bias']:+.2f} (unit-level) to {ok[0]['cluster_bias']:+.2f} at an edge cut of {ok[0]['edge_cut']:.0%}, "
                   f"but is {ok[-1]['cluster_bias']:+.2f} at {ok[-1]['edge_cut']:.0%}; with no community structure left it is not viable.")
    return out


def write_report(val: dict, peek: dict, sweep: list[dict], outdir: str | Path = "reports", plots: bool = True) -> dict:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    df = cells_frame(val)
    cols = ["design", "estimator", "mean_estimate", "bias", "rmse", "sd_estimate", "mean_se", "coverage", "reject_h0"]
    names = ["Design", "Estimator", "Mean est.", "Bias", "RMSE", "SD of est.", "Mean SE", "CI coverage", "Rejects H0"]
    hl = headlines(val, peek, sweep)
    md = [f"# interfex validation report\n\nMonte Carlo with {val['replicates']} replicates per cell, seed {val['seed']}. "
          "Truth is the exact global effect (everyone treated minus nobody treated) computed from the simulator. "
          "CI coverage is of that truth; 'Rejects H0' is the share of runs with p < 0.05 for 'global effect = 0'.\n", "## Headlines\n"]
    md += [f"- {h}" for h in hl]
    md.append("\n## Worlds\n")
    for k, v in val["worlds"].items():
        md.append(f"- **{k}**: " + ", ".join(f"{a} = {b:.3f}" if isinstance(b, float) else f"{a} = {b}" for a, b in v.items()))
    for sc in df.scenario.unique():
        sub = df[df.scenario == sc]
        md.append(f"\n## {sc}\n\nTrue global effect: {sub.truth.iloc[0]:+.4f}\n\n" + _table(sub, cols, names))
    sw = pd.DataFrame(sweep)
    md.append("\n## Cluster quality sweep (network with spillover 0.4)\n\n" + _table(sw, ["p_out", "edge_cut", "clusters", "purity", "viable", "unit_bias", "cluster_bias", "unit_rmse", "cluster_rmse", "cluster_coverage"],
              ["p_out", "Edge cut", "Clusters", "Purity", "Viable", "Unit bias", "Cluster bias", "Unit RMSE", "Cluster RMSE", "Cluster coverage"]))
    md.append(f"\n## Sequential testing ({peek['looks']} looks, {peek['n_per_arm_planned']} per arm planned, delta_plan {peek['delta_plan']})\n")
    for eff, res in peek["effects"].items():
        rows = [{"rule": k, "reject": v["reject_rate"], "frac": v["mean_sample_fraction"]} for k, v in res.items() if not k.startswith("_")]
        label = "false-positive rate" if float(eff) == 0 else "power"
        md.append(f"\nTrue effect {eff} ({label}):\n\n" + _table(pd.DataFrame(rows), ["rule", "reject", "frac"], ["Rule", "Rejection rate", "Mean share of planned sample used"]))
        md.append(f"\nConfidence sequence covers the truth at every look: {res['_confidence_sequence_covers_at_all_looks']:.1%}\n")
    (out / "validation.md").write_text("\n".join(md), encoding="utf-8")
    (out / "validation.json").write_text(json.dumps({"validation": val, "sweep": sweep, "peeking": peek, "headlines": hl}, indent=2, default=float), encoding="utf-8")
    if plots:
        try:
            from .plots import make_plots
            make_plots(val, peek, sweep, out)
        except ImportError:
            pass
    return {"markdown": str(out / "validation.md"), "json": str(out / "validation.json")}
