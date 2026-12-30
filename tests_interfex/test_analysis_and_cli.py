import numpy as np
import pandas as pd
import pytest

from interfex.analysis import analyze_experiment, monitor
from interfex.cli import main, make_data
from interfex.design import Design
from interfex.simulate import NetworkWorld
from interfex.validation import cluster_quality_sweep, run_cell, run_validation
from interfex.report import write_report, headlines
from interfex.sequential import peeking_study


def _unit_df(seed=0, effect=0.4, n=6000):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    t = rng.integers(0, 2, n)
    return pd.DataFrame({"arm": t, "x": x, "y": 0.8 * x + effect * t + rng.normal(size=n)})


def test_analyze_clean_unit_experiment_finds_the_effect_without_warnings():
    r = analyze_experiment(_unit_df(), covariate="x")
    assert r["warnings"] == [] and r["primary"]["method"] == "CUPED" and r["primary"]["lo"] < 0.4 < r["primary"]["hi"] and r["primary"]["p"] < 1e-6
    assert r["primary"]["se"] < r["estimates"][0]["se"]                      # CUPED is tighter than the plain difference


def test_analyze_flags_sample_ratio_mismatch_and_refuses_a_verdict():
    df = _unit_df()
    broken = pd.concat([df[df.arm == 0], df[df.arm == 1].sample(frac=0.8, random_state=0)])
    r = analyze_experiment(broken)
    assert r["srm_p"] < 0.01 and any("mismatch" in w.lower() for w in r["warnings"]) and r["verdict"].startswith("Do not interpret")


def test_analyze_cluster_experiment_reports_design_effect_and_marks_naive_as_invalid():
    df = make_data("network", seed=3)
    r = analyze_experiment(df, covariate="x", cluster="community", randomized_by="cluster")
    assert r["design_effect"] > 2 and r["arms"]["counted_in"] == "clusters"
    assert "INVALID" in r["estimates"][0]["method"] and r["primary"]["method"].endswith("CUPED")
    assert r["estimates"][0]["se"] < r["primary"]["se"]                      # the naive interval is too narrow
    assert any("Design effect" in w for w in r["warnings"])


def test_cluster_design_without_a_cluster_column_is_an_error():
    with pytest.raises(ValueError):
        analyze_experiment(_unit_df(), randomized_by="cluster")


def test_monitor_is_always_valid_and_can_stop_on_a_real_effect():
    out = monitor(_unit_df(effect=0.5, n=8000), covariate="x", looks=8)
    assert out.always_valid_p.is_monotonic_decreasing and (np.diff(out.ci_low) >= 0).all() and (np.diff(out.ci_high) <= 0).all()
    assert out.can_stop.iloc[-1]
    null = monitor(_unit_df(effect=0.0, n=8000, seed=5), covariate="x", looks=8)
    assert not null.can_stop.iloc[-1]


def test_run_cell_and_validation_report_the_documented_columns():
    w = NetworkWorld.make(n=900, n_blocks=9, seed=1)
    rows = run_cell(w, Design("unit"), 30, np.random.default_rng(0))
    assert {"estimator", "truth", "bias", "rmse", "coverage", "reject_h0", "mean_se"} <= set(rows[0])
    val = run_validation(R=20, seed=0, n_network=900, n_market=800)
    assert {c["scenario"][:2] for c in val["cells"]} == {"S0", "S1", "S2", "S3"}


def test_cluster_sweep_marks_structureless_graphs_as_not_viable():
    rows = cluster_quality_sweep(p_outs=(0.0015, 0.02), R=20, n=1500)
    assert rows[0]["viable"] and not rows[1]["viable"] and "cluster_bias" not in rows[1]


def test_report_writes_files_and_every_headline_is_computed(tmp_path):
    val = run_validation(R=20, seed=0, n_network=900, n_market=800)
    sweep = cluster_quality_sweep(p_outs=(0.0015, 0.004), R=20, n=1200)
    peek = peeking_study(R=500, looks=5)
    paths = write_report(val, peek, sweep, tmp_path, plots=False)
    text = open(paths["markdown"]).read()
    assert "## Headlines" in text and "S2 marketplace" in text and len(headlines(val, peek, sweep)) >= 6


def test_cli_make_data_then_analyze_roundtrip(tmp_path, capsys):
    f = tmp_path / "exp.csv"
    assert main(["make-data", str(f), "--kind", "marketplace"]) == 0
    assert main(["analyze", str(f), "--covariate", "x", "--cluster", "segment", "--randomized-by", "cluster"]) == 0
    out = capsys.readouterr().out
    assert "Experiment analysis" in out and "INVALID" in out
