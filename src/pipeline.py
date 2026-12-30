"""Training pipeline steps (each is idempotent and re-runnable): retriever -> features -> indexes -> ranker."""
from __future__ import annotations

import gc
import time

import numpy as np

from .baselines import SvdEncoder
from .data_pipeline import load_processed, split_windows
from .features import FeatureStore, positives_by_user
from .ranker import build_ranker_dataset, train_ranker
from .service import load_encoder
from .utils import artifacts_dir, get_logger, reports_dir, save_json, set_seed, timer
from .vector_index import NumpyIndex, build_indexes

log = get_logger("pipeline")


def train_retriever(cfg: dict) -> None:
    set_seed(cfg["seed"])
    events, catalog, split = load_processed(cfg)
    tower = split_windows(events, split)["tower"]
    art, kind = artifacts_dir(cfg), cfg["retrieval"]["type"]
    svd = SvdEncoder(cfg["svd"]["n_components"], cfg["seed"], cfg["two_tower"]["history_decay"])
    if kind == "svd":
        with timer("fit SVD retriever", log):
            svd.fit(tower, catalog, cfg["labels"]).save(art / "encoder_svd.pkl")
        return
    from .two_tower import fit_two_tower

    with timer("train two-tower", log):
        enc, history = fit_two_tower(tower, catalog, cfg, cfg["seed"])
    enc.save(art / "encoder_two_tower")
    save_json(history, reports_dir(cfg) / "two_tower_training.json")
    del enc, history
    gc.collect()
    with timer("fit SVD baseline (for the ablation)", log):
        svd.fit(tower, catalog, cfg["labels"]).save(art / "encoder_svd_baseline.pkl")


def build_features(cfg: dict) -> None:
    events, catalog, split = load_processed(cfg)
    art = artifacts_dir(cfg)
    for name in ("T1", "T2"):
        with timer(f"feature store as of {name}", log):
            FeatureStore.build(events, catalog, split[name], cfg).save(art / f"store_{name}.pkl")


def build_index(cfg: dict) -> None:
    art = artifacts_dir(cfg)
    encoder = load_encoder(art, cfg["retrieval"]["type"])
    for name in ("T1", "T2"):
        store = FeatureStore.load(art / f"store_{name}.pkl")
        ids = store.catalog_items()
        with timer(f"embed + index {len(ids)} items ({name})", log):
            build_indexes(cfg, name, ids, encoder.encode_items(ids), serving=(name == "T2"))


def train_ranker_step(cfg: dict) -> dict:
    set_seed(cfg["seed"])
    events, catalog, split = load_processed(cfg)
    art = artifacts_dir(cfg)
    encoder = load_encoder(art, cfg["retrieval"]["type"])
    store = FeatureStore.load(art / "store_T1.pkl")                  # features as of T1 (tower-window data only)
    index = NumpyIndex.load(art / "index_T1.npz")                   # index as of T1
    positives = positives_by_user(split_windows(events, split)["ranker"], cfg["labels"], store,
                                  cfg["retrieval"]["exclude_seen"])
    users = [u for u in positives if store.has_user(u)]
    rng = np.random.default_rng(cfg["seed"])
    if len(users) > cfg["ranker"]["max_users"]:
        users = list(rng.choice(users, cfg["ranker"]["max_users"], replace=False))
    with timer("build ranker dataset", log):
        X, y, groups, _, stats = build_ranker_dataset(users, encoder, index, store, positives, cfg)
    log.info("ranker dataset: %s", stats)
    with timer("train ranker", log):
        ranker, info = train_ranker(X, y, groups, cfg, cfg["seed"])
    ranker.save(art / "ranker.joblib")
    version = time.strftime("%Y%m%d%H%M%S")
    meta = {"version": version, "retrieval_type": cfg["retrieval"]["type"], "ranker_type": ranker.kind,
            "T1": split["T1"], "T2": split["T2"], "dataset": cfg["data"]["source"]}
    save_json(meta, art / "meta.json")
    report = {"dataset": stats, **info, "meta": meta}
    save_json(report, reports_dir(cfg) / "ranker_training.json")
    return report
