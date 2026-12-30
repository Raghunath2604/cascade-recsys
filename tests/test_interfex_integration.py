"""Integration tests verifying the Shelfwise × Interfex bridge and combined suite."""
from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from evaluation.ab_cuped import (
    analyze,
    minimum_detectable_effect,
    required_n_per_arm,
    srm_p_value,
    welch_ttest,
)
from evaluation.interfex_suite import run_interfex_suite, run_validation_suite
from interfex import diagnostics as ix_diag
from interfex import estimators as ix_est


def test_ab_cuped_matches_interfex_primitives():
    rng = np.random.default_rng(42)
    x_c = rng.normal(size=400)
    x_t = rng.normal(size=400)
    y_c = 0.6 * x_c + rng.normal(size=400)
    y_t = 0.6 * x_t + rng.normal(size=400) + 0.2

    res = analyze(y_c, x_c, y_t, x_t, alpha=0.05, power=0.8)
    assert res["engine"] == "interfex"
    assert "covariate_smd" in res

    y_all = np.r_[y_c, y_t]
    x_all = np.r_[x_c, x_t]
    t_all = np.r_[np.zeros(len(y_c), dtype=int), np.ones(len(y_t), dtype=int)]
    ix_naive = ix_est.diff_in_means(y_all, t_all, alpha=0.05)
    ix_cup = ix_est.cuped(y_all, t_all, x_all, alpha=0.05)
    ours_naive = welch_ttest(y_c, y_t, alpha=0.05)

    assert abs(ours_naive["diff"] - ix_naive.est) < 1e-12
    assert abs(ours_naive["p"] - ix_naive.p) < 1e-12
    assert abs(res["cuped"]["diff"] - ix_cup.est) < 1e-12
    assert abs(res["cuped"]["se"] - ix_cup.se) < 1e-12
    assert abs(res["variance_reduction"] - ix_cup.extra["variance_reduction"]) < 1e-12
    assert abs(res["srm_p"] - ix_diag.srm_p_value(len(y_c), len(y_t))) < 1e-12
    assert abs(srm_p_value(500, 520) - ix_diag.srm_p_value(500, 520)) < 1e-12
    assert abs(minimum_detectable_effect(1.0, 1000) - ix_diag.mde(1.0, 1000)) < 1e-12
    assert abs(required_n_per_arm(1.0, 0.1) - ix_diag.sample_size_per_arm(1.0, 0.1)) < 1e-12


def test_validation_suite_shape_and_invariants():
    out = run_validation_suite(R_val=15, R_sweep=10, R_peek=200, n_network=600, n_market=800, seed=1)
    assert out["interfex_version"]
    assert len(out["validation"]["cells"]) >= 10
    assert len(out["cluster_sweep"]["rows"]) == 6
    assert "peeking" in out and "0.0" in out["peeking"]["effects"] and "0.2" in out["peeking"]["effects"]
    for row in out["cluster_sweep"]["rows"]:
        assert abs(row["theory_bias_neg_gamma_cut"] + 0.4 * row["edge_cut"]) < 1e-12


def test_interfex_suite_end_to_end_and_console_endpoint(tmp_path):
    from src.api import create_app
    from src.cli import LITE, run_step
    from src.utils import deep_update, load_config

    cfg = deep_update(load_config("configs/config.yaml"), LITE)
    cfg["data"]["source"] = "synthetic"
    cfg["data"]["synthetic"].update(n_users=450, n_items=220, days=40)
    cfg["paths"].update(
        processed_dir=str(tmp_path / "processed"),
        artifacts_dir=str(tmp_path / "artifacts"),
        reports_dir=str(tmp_path / "reports"),
    )
    cfg["ranker"].update(max_users=500, n_estimators=20)
    cfg["experiment"].update(n_users=160, sessions=3, pre_sessions=2, k=5)

    for step in ("prepare", "train-retriever", "build-features", "build-index", "train-ranker"):
        run_step(step, cfg)

    res = run_interfex_suite(cfg, quick=True)
    assert (tmp_path / "reports" / "interfex_validation.json").exists()
    assert (tmp_path / "reports" / "interfex_retailrocket.json").exists()
    rr = res["retailrocket"]
    assert "popularity" in rr["experiments"] and "single_stage" in rr["experiments"]
    assert len(rr["experiments"]["popularity"]["monitor"]) >= 1
    assert rr["multiple_testing"]["m"] >= 2

    app = create_app(cfg)
    client = TestClient(app)
    r = client.get("/api/v1/interfex")
    assert r.status_code == 200
    body = r.json()
    assert body["interfex_validation"] is not None
    assert body["interfex_retailrocket"] is not None
