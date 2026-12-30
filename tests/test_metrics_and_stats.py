import math

import numpy as np

from evaluation.ab_cuped import (
    aa_test,
    analyze,
    cuped_adjust,
    cuped_theta,
    required_n_per_arm,
    srm_p_value,
    welch_ttest,
)
from evaluation.offline_metrics import list_diversity, mrr_at_k, ndcg_at_k, recall_at_k


def test_ranking_metrics_on_known_cases():
    rel = {2, 5}
    ranked = [9, 2, 7, 5]
    assert recall_at_k(ranked, rel, 2) == 0.5 and recall_at_k(ranked, rel, 4) == 1.0
    assert mrr_at_k(ranked, rel, 10) == 0.5
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    idcg = 1 / math.log2(2) + 1 / math.log2(3)
    assert abs(ndcg_at_k(ranked, rel, 4) - dcg / idcg) < 1e-12
    assert ndcg_at_k([2, 5], rel, 2) == 1.0 and recall_at_k([1], set(), 1) == 0.0


def test_list_diversity():
    assert list_diversity(np.array([1, 1, 1])) == 0.0
    assert list_diversity(np.array([1, 2, 3])) == 1.0
    assert list_diversity(np.array([-1, -1])) == 1.0                # unknown categories count as distinct


def test_cuped_reduces_variance_by_rho_squared_and_is_unbiased():
    rng = np.random.default_rng(0)
    n, rho = 20000, 0.7
    x = rng.normal(size=n)
    noise = rng.normal(size=n)
    y0 = rho * x + math.sqrt(1 - rho ** 2) * noise
    arm = rng.random(n) < 0.5
    y = y0 + 0.1 * arm
    theta = cuped_theta(y, x)
    adj = cuped_adjust(y, x, theta, x.mean())
    reduction = 1 - np.var(adj) / np.var(y)
    assert abs(reduction - rho ** 2) < 0.03
    base = welch_ttest(y[~arm], y[arm])
    cup = welch_ttest(adj[~arm], adj[arm])
    assert abs(cup["diff"] - 0.1) < 0.03 and cup["se"] < base["se"] * 0.8


def test_welch_matches_scipy():
    from scipy import stats
    rng = np.random.default_rng(1)
    a, b = rng.normal(0, 1, 300), rng.normal(0.2, 1.5, 250)
    ours = welch_ttest(a, b)
    ref = stats.ttest_ind(b, a, equal_var=False)
    assert abs(ours["p"] - ref.pvalue) < 1e-9 and abs(ours["t"] - ref.statistic) < 1e-9


def test_aa_false_positive_rate_close_to_alpha():
    rng = np.random.default_rng(2)
    y = rng.normal(size=4000)
    x = 0.6 * y + rng.normal(size=4000)
    r = aa_test(y, x, 400, 0.05, rng)
    assert 0.02 < r["false_positive_rate_naive"] < 0.09 and 0.02 < r["false_positive_rate_cuped"] < 0.09


def test_srm_detects_imbalance_and_accepts_balance():
    assert srm_p_value(5000, 5020) > 0.5
    assert srm_p_value(5000, 5600) < 0.001


def test_required_sample_size_formula():
    # classic: sd=1, delta=0.1, alpha=.05, power=.8 -> ~1568 per arm
    assert abs(required_n_per_arm(1.0, 0.1) - 1568) < 5


def test_analyze_end_to_end_keys():
    rng = np.random.default_rng(3)
    x_c, x_t = rng.normal(size=500), rng.normal(size=500)
    r = analyze(0.5 * x_c + rng.normal(size=500), x_c, 0.5 * x_t + rng.normal(size=500) + 0.3, x_t)
    assert r["cuped"]["significant"] and r["variance_reduction"] > 0.1 and r["srm_p"] > 0.05


def test_policy_memo_is_keyed_by_k():
    from evaluation.ab_cuped import _memo
    calls = []
    f = _memo(lambda u, k: calls.append((u, k)) or list(range(k)))
    assert len(f(1, 100)) == 100 and len(f(1, 10)) == 10      # regression: k=10 must not reuse the k=100 slate
    assert f(1, 10) == list(range(10)) and len(calls) == 2


def test_drift_psi_detects_shift():
    from evaluation.drift import psi, severity

    rng = np.random.default_rng(7)
    ref = rng.normal(0.0, 1.0, 5000)
    same = rng.normal(0.0, 1.0, 5000)
    shifted = rng.normal(1.2, 1.0, 5000)
    assert psi(ref, same) < 0.05 and severity(psi(ref, same)) == "stable"
    assert psi(ref, shifted) > 0.25 and severity(psi(ref, shifted)) == "major"
