"""Command line entry point:  python -m src.cli <command> [--config ...] [--set a.b=c ...]

Commands: prepare | train-retriever | build-features | build-index | sync-qdrant | train-ranker |
          ablation | experiment | ope | interfex | drift | export-onnx | benchmark | serve | all | smoke
"""
from __future__ import annotations

import argparse
import copy
import shutil
import sys
import tempfile
from pathlib import Path

from .utils import deep_update, get_logger, load_config, parse_overrides

log = get_logger("cli")
TRAIN_STEPS = ["prepare", "train-retriever", "build-features", "build-index", "train-ranker"]
EVAL_STEPS = ["ablation", "experiment", "ope", "benchmark"]
LITE = {"retrieval": {"type": "svd", "serving_backend": "numpy"}, "ranker": {"type": "sklearn"},
        "cache": {"backend": "memory"}}


def run_step(name: str, cfg: dict) -> None:
    log.info("=== %s ===", name)
    if name == "prepare":
        from .data_pipeline import prepare
        prepare(cfg)
    elif name == "train-retriever":
        from .pipeline import train_retriever
        train_retriever(cfg)
    elif name == "build-features":
        from .pipeline import build_features
        build_features(cfg)
    elif name == "build-index":
        from .pipeline import build_index
        build_index(cfg)
    elif name == "sync-qdrant":
        from .utils import artifacts_dir
        from .vector_index import NumpyIndex, QdrantIndex, index_path

        idx = NumpyIndex.load(index_path(cfg, "T2"))
        q = cfg["retrieval"]["qdrant"]
        QdrantIndex(q, f"{q['collection_prefix']}_T2", idx.emb.shape[1]).build(idx.ids, idx.emb)
        log.info("Synced %d vectors from %s to Qdrant collection %s_T2",
                 len(idx), artifacts_dir(cfg), q["collection_prefix"])
    elif name == "train-ranker":
        from .pipeline import train_ranker_step
        train_ranker_step(cfg)
    elif name == "ablation":
        from evaluation.ablation import run_ablation
        run_ablation(cfg)
    elif name == "experiment":
        from evaluation.ab_cuped import run_experiment
        run_experiment(cfg)
    elif name == "ope":
        from evaluation.ope import run_ope
        run_ope(cfg)
    elif name == "interfex":
        from evaluation.interfex_suite import run_interfex_suite
        run_interfex_suite(cfg)
    elif name == "drift":
        from evaluation.drift import run_drift
        run_drift(cfg)
    elif name == "export-onnx":
        from evaluation.export_onnx import export_and_verify
        export_and_verify(cfg)
    elif name == "benchmark":
        from evaluation.benchmark import run_benchmark
        run_benchmark(cfg)
    else:
        raise SystemExit(f"unknown command {name}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m src.cli", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "command",
        choices=TRAIN_STEPS + ["sync-qdrant"] + EVAL_STEPS + ["interfex", "drift", "export-onnx", "serve", "all", "train", "smoke"],
    )
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VAL")
    ap.add_argument("--lite", action="store_true", help="dependency-light mode: SVD retriever, sklearn ranker, numpy index, memory cache")
    args = ap.parse_args(argv)

    overrides = parse_overrides(args.overrides)
    if args.lite or args.command == "smoke":
        overrides = deep_update(copy.deepcopy(LITE), overrides)
    cfg = load_config(args.config, overrides)

    if args.command == "smoke":
        tmp = Path(tempfile.mkdtemp(prefix="recsys_smoke_"))
        cfg["data"]["source"] = "synthetic"
        cfg["data"]["synthetic"].update(n_users=1200, n_items=600, days=50)
        cfg["paths"].update(processed_dir=str(tmp / "processed"), artifacts_dir=str(tmp / "artifacts"),
                            reports_dir=str(tmp / "reports"))
        cfg["retrieval"]["qdrant"]["path"] = str(tmp / "qdrant")          # keep Qdrant local files in the temp dir
        cfg["ranker"].update(max_users=1500, n_estimators=60)
        cfg["experiment"].update(n_users=400, sessions=3, aa_iterations=100)
        cfg["evaluation"]["n_users"] = 300
        cfg["benchmark"].update(n_users=100, requests=300)
        for step in TRAIN_STEPS + EVAL_STEPS:
            run_step(step, cfg)
        log.info("SMOKE TEST PASSED (outputs in %s)", tmp)
        shutil.rmtree(tmp, ignore_errors=True)
        return
    if args.command == "serve":
        import uvicorn
        uvicorn.run("src.api:app", host="0.0.0.0", port=8000, workers=1)
        return
    steps = {"all": TRAIN_STEPS + EVAL_STEPS, "train": TRAIN_STEPS}.get(args.command, [args.command])
    for step in steps:
        run_step(step, cfg)


if __name__ == "__main__":
    main(sys.argv[1:])
