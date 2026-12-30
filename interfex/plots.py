"""Optional figures (needs matplotlib)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .validation import cells_frame

PET, SAF, GREY, INK = "#0D5C6D", "#D99A00", "#9AA9B6", "#0E1A26"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#E6EAEE", lw=0.7)
    ax.set_axisbelow(True)


def make_plots(val: dict, peek: dict, sweep: list[dict], out: Path) -> None:
    df = cells_frame(val)
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
    ax = axs[0]; _style(ax)
    rows = [("S1 network, positive spillover", "unit-level", "difference in means", "network\nunit-level"), ("S1 network, positive spillover", "cluster (oracle communities)", "cluster-level ratio", "network\ncluster"),
            ("S2 marketplace, scarce supply", "unit-level", "difference in means", "market\nunit-level"), ("S2 marketplace, scarce supply", "cluster (segments)", "cluster-level ratio", "market\nsegment")]
    for k, (sc, d, e, lab) in enumerate(rows):
        r = df[(df.scenario == sc) & (df.design == d) & (df.estimator == e)].iloc[0]
        x = k + (k // 2) * 0.6
        ax.bar(x, r.mean_estimate, 0.7, color=GREY if "unit" in d else PET, yerr=r.sd_estimate, ecolor=INK, capsize=3)
        ax.plot([x - 0.45, x + 0.45], [r.truth, r.truth], color=SAF, lw=2.6)
    ax.set_xticks([k + (k // 2) * 0.6 for k in range(4)])
    ax.set_xticklabels([r[3] for r in rows], fontsize=8)
    ax.set_title("Estimate (bar, +-1 SD) vs true global effect (saffron line)", fontsize=9, loc="left")
    ax = axs[1]; _style(ax)
    ok = [r for r in sweep if r["viable"]]
    ax.plot([r["edge_cut"] for r in ok], [r["cluster_bias"] for r in ok], "o-", color=PET, label="cluster-randomised")
    ax.plot([r["edge_cut"] for r in ok], [r["unit_bias"] for r in ok], "s--", color=GREY, label="unit-level")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlabel("share of edges crossing clusters"); ax.set_ylabel("bias vs global effect"); ax.legend(frameon=False, fontsize=8)
    ax.set_title("Clustering helps only as far as clusters\ncontain the spillover", fontsize=9, loc="left")
    ax = axs[2]; _style(ax)
    e0 = peek["effects"]["0.0"]
    names = ["fixed (look once)", "naive peeking", "Pocock", "O'Brien-Fleming", "mSPRT (always valid)"]
    ax.bar(range(len(names)), [e0[n]["reject_rate"] for n in names], color=[PET, SAF, PET, PET, PET])
    ax.axhline(0.05, color=INK, lw=0.8, ls="--")
    ax.set_xticks(range(len(names))); ax.set_xticklabels(["fixed", "naive\npeeking", "Pocock", "OBF", "mSPRT"], fontsize=8)
    ax.set_ylabel("false-positive rate (true effect = 0)"); ax.set_title(f"Peeking {peek['looks']} times", fontsize=9, loc="left")
    fig.tight_layout(); fig.savefig(out / "validation.png", dpi=150); plt.close(fig)
