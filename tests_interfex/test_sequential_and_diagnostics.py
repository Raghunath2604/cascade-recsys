import numpy as np
import pytest

from interfex import diagnostics as G
from interfex import estimators as E
from interfex import sequential as S
from interfex.design import Design
from interfex.simulate import NetworkWorld


def test_peeking_inflates_false_positives_and_corrections_control_them():
    r = S.peeking_study(R=3000, looks=5, seed=1)
    null = r["effects"]["0.0"]
    assert null["naive peeking"]["reject_rate"] > 0.11
    for rule in ("Pocock", "O'Brien-Fleming", "fixed (look once)"):
        assert null[rule]["reject_rate"] < 0.075
    assert null["mSPRT (always valid)"]["reject_rate"] < 0.05


def test_sequential_rules_trade_power_for_early_stopping():
    alt = S.peeking_study(R=3000, looks=5, seed=2)["effects"]["0.2"]
    assert alt["fixed (look once)"]["reject_rate"] > 0.72
    assert alt["O'Brien-Fleming"]["mean_sample_fraction"] < 1.0 and alt["Pocock"]["mean_sample_fraction"] < alt["fixed (look once)"]["mean_sample_fraction"]


def test_group_sequential_boundaries_have_the_textbook_shape():
    obf, poc = S.group_sequential_bounds(5, 0.05, "obf"), S.group_sequential_bounds(5, 0.05, "pocock")
    assert np.all(np.diff(obf) < 0) and obf[-1] == pytest.approx(2.04, abs=0.03)
    assert np.allclose(poc, poc[0]) and poc[0] == pytest.approx(2.41, abs=0.03)


def test_always_valid_p_is_monotone_and_confidence_sequence_is_nested():
    th, v = np.array([.1, .3, .2, .5, .1]), np.array([.04, .02, .01, .005, .0025])
    p = S.always_valid_p(S.msprt_log_lambda(th, v, 0.04))
    lo, hi = S.always_valid_ci(th, v, 0.04)
    assert np.all(np.diff(p) <= 0) and np.all(np.diff(lo) >= 0) and np.all(np.diff(hi) <= 0)


def test_confidence_sequence_covers_at_every_look_simultaneously():
    r = S.peeking_study(R=3000, looks=8, seed=3)
    for res in r["effects"].values():
        assert res["_confidence_sequence_covers_at_all_looks"] >= 0.95


# ------------------------------------------------------------------ diagnostics
def test_srm_flags_imbalance_and_accepts_balance():
    assert G.srm_p_value(5000, 5030) > 0.5 and G.srm_p_value(5000, 5600) < 1e-4
    assert G.srm_p_value(7000, 3000, 0.3) > 0.5


def test_icc_estimator_recovers_a_known_value():
    rng = np.random.default_rng(0)
    k, m, icc = 200, 30, 0.3
    u = rng.normal(0, np.sqrt(icc), k)
    y = np.repeat(u, m) + rng.normal(0, np.sqrt(1 - icc), k * m)
    assert G.icc_anova(y, np.repeat(np.arange(k), m)) == pytest.approx(icc, abs=0.04)
    assert G.design_effect(m, icc) == pytest.approx(1 + 29 * 0.3)


def test_mde_and_sample_size_are_inverses_and_match_the_textbook():
    n = G.sample_size_per_arm(1.0, 0.1)
    assert n == pytest.approx(1568, abs=5) and G.mde(1.0, n) == pytest.approx(0.1, rel=1e-3)
    assert G.sample_size_per_arm(1.0, 0.1, deff=3.0) == pytest.approx(3 * n)


def test_benjamini_hochberg_controls_the_fdr_and_adjustments_are_ordered():
    rng = np.random.default_rng(0)
    fdp = []
    for _ in range(200):
        true_effect = np.r_[np.ones(200, bool), np.zeros(800, bool)]
        z = rng.normal(np.where(true_effect, 3.0, 0.0), 1.0)
        p = 2 * (1 - __import__("scipy.stats", fromlist=["norm"]).norm.cdf(np.abs(z)))
        rej = G.adjust_pvalues(p, "bh") < 0.05
        fdp.append((rej & ~true_effect).sum() / max(rej.sum(), 1))
    assert np.mean(fdp) < 0.07
    p = rng.random(50) * 0.1
    assert np.all(G.adjust_pvalues(p, "bonferroni") >= G.adjust_pvalues(p, "holm") - 1e-12) and np.all(G.adjust_pvalues(p, "holm") >= p)


def test_aa_rejection_rate_is_near_alpha_for_valid_design_estimator_pairs():
    w = NetworkWorld.make(n=2000, n_blocks=20, seed=9)
    x = w.pre_covariate(np.random.default_rng(0))
    unit = G.aa_rejection_rate(lambda r: Design("unit").assign(w.n, r), x, E.diff_in_means, 400)
    clu = G.aa_rejection_rate(lambda r: Design("cluster", w.labels).assign(w.n, r), x, lambda y, t: E.cluster_ratio(y, t, w.labels), 400)
    assert 0.02 <= unit <= 0.08 and 0.02 <= clu <= 0.09
