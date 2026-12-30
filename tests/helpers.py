"""Builds (once per process) a tiny end-to-end lite stack on synthetic data for tests."""
from __future__ import annotations

import copy
import functools
import tempfile
from pathlib import Path

from src.utils import deep_update, load_config

SMALL = {
    "seed": 7,
    "data": {"source": "synthetic", "synthetic": {"n_users": 900, "n_items": 400, "n_categories": 12, "days": 50}},
    "retrieval": {"type": "svd", "serving_backend": "numpy"},
    "svd": {"n_components": 16},
    "ranker": {"type": "sklearn", "max_users": 1200, "n_estimators": 40},
    "cache": {"backend": "memory", "ttl_seconds": 300},
    "experiment": {"n_users": 250, "sessions": 3, "aa_iterations": 60, "pre_sessions": 3},
    "evaluation": {"n_users": 200},
    "benchmark": {"n_users": 60, "requests": 120},
}


def small_cfg(tmp: Path) -> dict:
    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "configs" / "config.yaml", copy.deepcopy(SMALL))
    deep_update(cfg, {"paths": {"processed_dir": str(tmp / "processed"), "artifacts_dir": str(tmp / "artifacts"),
                                "reports_dir": str(tmp / "reports")}})
    return cfg


@functools.lru_cache(maxsize=1)
def lite_stack() -> dict:
    from src.cli import run_step

    tmp = Path(tempfile.mkdtemp(prefix="recsys_test_"))
    cfg = small_cfg(tmp)
    for step in ["prepare", "train-retriever", "build-features", "build-index", "train-ranker"]:
        run_step(step, cfg)
    return cfg
