import numpy as np
import pytest
from scipy import stats

from interfex import design as D
from interfex import estimators as E
from interfex.design import Design
from interfex.graph import edge_cut_fraction, label_propagation, purity, sbm
from interfex.simulate import MarketplaceWorld, NetworkWorld


# ------------------------------------------------------------------ graph
def test_sbm_is_symmetric_loopless_and_has_community_structure():
    a, block = sbm(600, 6, 0.15, 0.002, np.random.default_rng(0))
    assert (a != a.T).nnz == 0 and a.diagonal().sum() == 0
    assert edge_cut_fraction(a, block) < 0.2


def test_label_propagation_recovers_blocks():
    a, block = sbm(900, 9, 0.15, 0.002, np.random.default_rng(1))
    lp = label_propagation(a, np.random.default_rng(1))
    assert purity(lp, block) > 0.95 and 5 <= lp.max() + 1 <= 20


def test_edge_cut_fraction_on_a_known_graph():
    from scipy import sparse
    a = sparse.csr_matrix(np.array([[0, 1, 1, 0], [1, 0, 0, 0], [1, 0, 0, 1], [0, 0, 1, 0]]))
    assert edge_cut_fraction(a, np.array([0, 0, 1, 1])) == pytest.approx(1 / 3)      # undirected edges 0-1, 0-2, 2-3: only 0-2 crosses


# ------------------------------------------------------------------ designs
def test_bernoulli_share_and_complete_count():
    rng = np.random.default_rng(0)
    assert abs(D.bernoulli(20000, 0.3, rng).mean() - 0.3) < 0.01
    assert D.complete(1001, 0.5, rng).sum() == 500


def test_cluster_design_treats_whole_clusters_and_hits_target_share():
    labels = np.repeat(np.arange(40), 25)
    t = D.cluster(labels, 0.5, np.random.default_rng(3))
    per = np.bincount(labels, weights=t)
    assert set(np.unique(per)) <= {0.0, 25.0} and abs(t.mean() - 0.5) < 0.06


def test_cluster_design_refuses_degenerate_clustering():
    with pytest.raises(ValueError):
        D.cluster(np.zeros(100, dtype=int), 0.5, np.random.default_rng(0))


# ------------------------------------------------------------------ worlds and ground truth
def test_network_global_effect_equals_direct_plus_spillover():
    w = NetworkWorld.make(n=600, n_blocks=6, seed=2)
    share = float((w.deg > 0).mean())
    assert w.global_effect() == pytest.approx(w.tau + w.gamma * share, abs=1e-9)


def test_marketplace_global_effect_zero_when_scarce_and_full_when_abundant():
    assert MarketplaceWorld.make(seed=1, supply_ratio=1.0).global_effect() == pytest.approx(0.0, abs=1e-9)
    w = MarketplaceWorld.make(seed=1, supply_ratio=1.5)
    assert w.global_effect() == pytest.approx(w.lift * w.d0.mean(), rel=1e-9)


def test_pre_covariate_is_the_untreated_baseline():
    w = NetworkWorld.make(n=2000, n_blocks=20, seed=3)
    rng = np.random.default_rng(0)
    y0 = w.outcomes(np.zeros(w.n), rng)
    assert np.corrcoef(y0, w.pre_covariate(rng))[0, 1] > 0.4


# ------------------------------------------------------------------ estimators
def test_difference_in_means_matches_scipy_welch():
    rng = np.random.default_rng(0)
    y = np.r_[rng.normal(0, 1, 300), rng.normal(0.2, 1.6, 250)]
    t = np.r_[np.zeros(300, int), np.ones(250, int)]
    e, ref = E.diff_in_means(y, t), stats.ttest_ind(y[t == 1], y[t == 0], equal_var=False)
    assert e.p == pytest.approx(ref.pvalue, rel=1e-6) and e.est == pytest.approx(y[t == 1].mean() - y[t == 0].mean())


def _mc(world, design, fn, R, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(R):
        t = design.assign(world.n, rng)
        out.append(fn(world.outcomes(t, rng), t, world.pre_covariate(rng)))
    return out


def test_unit_level_test_is_unbiased_without_interference_and_ci_is_calibrated():
    w = NetworkWorld.make(n=1500, n_blocks=15, seed=4, gamma=0.0)
    r = _mc(w, Design("unit"), lambda y, t, x: E.diff_in_means(y, t), 300)
    est = np.array([e.est for e in r])
    assert abs(est.mean() - w.global_effect()) < 3 * est.std() / np.sqrt(300)
    assert 0.90 <= np.mean([e.covers(w.global_effect()) for e in r]) <= 0.99


def test_unit_level_test_misses_spillover_and_cluster_randomisation_recovers_most_of_it():
    w = NetworkWorld.make(n=2400, n_blocks=24, seed=5)
    unit = np.mean([e.est for e in _mc(w, Design("unit"), lambda y, t, x: E.diff_in_means(y, t), 120)])
    clu = np.mean([e.est for e in _mc(w, Design("cluster", w.labels), lambda y, t, x: E.cluster_ratio(y, t, w.labels), 120)])
    g = w.global_effect()
    assert abs(unit - w.tau) < 0.05 and (g - unit) > 0.3          # naive sees only the direct effect
    assert abs(g - clu) < 0.5 * abs(g - unit)                      # clustering closes over half the gap


def test_marketplace_false_lift_under_unit_randomisation_and_fix_by_segment_randomisation():
    w = MarketplaceWorld.make(seed=6)
    unit = _mc(w, Design("unit"), lambda y, t, x: E.diff_in_means(y, t), 100)
    seg = _mc(w, Design("cluster", w.labels), lambda y, t, x: E.cluster_ratio(y, t, w.labels), 100)
    assert w.global_effect() == pytest.approx(0, abs=1e-9)
    assert np.mean([e.est for e in unit]) > 0.15 and np.mean([e.p < 0.05 for e in unit]) > 0.95
    assert abs(np.mean([e.est for e in seg])) < 0.02 and np.mean([e.p < 0.05 for e in seg]) < 0.12


def test_cuped_variance_reduction_matches_rho_squared():
    rng = np.random.default_rng(0)
    n, rho = 40000, 0.7
    x = rng.normal(size=n)
    y = rho * x + np.sqrt(1 - rho ** 2) * rng.normal(size=n)
    t = (rng.random(n) < 0.5).astype(int)
    e = E.cuped(y + 0.1 * t, t, x)
    assert abs(e.extra["variance_reduction"] - rho ** 2) < 0.03 and abs(e.est - 0.1) < 0.03


def test_cluster_ratio_needs_cluster_level_assignment():
    with pytest.raises(ValueError):
        E.cluster_ratio(np.arange(8.0), np.array([0, 1, 0, 1, 0, 1, 0, 1]), np.repeat([0, 1, 2, 3], 2))


def test_cluster_level_ci_is_calibrated_but_unit_level_ci_on_clustered_design_is_not():
    w = NetworkWorld.make(n=2400, n_blocks=24, seed=7, gamma=0.0)
    d = Design("cluster", w.labels)
    good = _mc(w, d, lambda y, t, x: E.cluster_ratio(y, t, w.labels), 300, seed=1)
    bad = _mc(w, d, lambda y, t, x: E.diff_in_means(y, t), 300, seed=1)
    g = w.global_effect()
    assert 0.90 <= np.mean([e.covers(g) for e in good]) <= 0.99
    assert np.mean([e.covers(g) for e in bad]) < 0.6


def test_exposure_regression_is_unbiased_when_spillover_is_linear():
    w = NetworkWorld.make(n=2400, n_blocks=24, seed=8)
    share = float((w.deg > 0).mean())
    r = _mc(w, Design("unit"), lambda y, t, x: E.exposure_regression(y, t, w.exposure(t), share), 200)
    est = np.array([e.est for e in r])
    assert abs(est.mean() - w.global_effect()) < 3 * est.std() / np.sqrt(200)
