"""Shared helpers: config loading, seeding, logging, IO and timing."""
from __future__ import annotations

import json
import logging
import os
import pickle
import random
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
import yaml

DAY_MS = 86_400_000
LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload)


def get_logger(name: str) -> logging.Logger:
    if not logging.getLogger().handlers:
        handler = logging.StreamHandler()
        if os.getenv("LOG_FORMAT", "text").lower() == "json":
            handler.setFormatter(_JsonFormatter())
        else:
            handler.setFormatter(logging.Formatter(LOG_FORMAT))
        root = logging.getLogger()
        root.setLevel(os.getenv("LOG_LEVEL", "INFO"))
        root.addHandler(handler)
    return logging.getLogger(name)


def deep_update(base: dict, upd: dict) -> dict:
    for key, val in upd.items():
        if isinstance(val, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], val)
        else:
            base[key] = val
    return base


def parse_overrides(pairs: list[str] | None) -> dict:
    """['a.b.c=1', 'x.y=[1,2]'] -> nested dict (values parsed as YAML)."""
    out: dict[str, Any] = {}
    for pair in pairs or []:
        key, _, raw = pair.partition("=")
        node = out
        parts = key.strip().split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    path = Path(path or os.getenv("CONFIG_PATH", "configs/config.yaml"))
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if overrides:
        deep_update(cfg, overrides)
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:  # torch is optional
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_df(df: pd.DataFrame, stem: str | Path) -> Path:
    """Write parquet when pyarrow is available, pickle otherwise. `stem` has no extension."""
    stem = Path(stem)
    ensure_dir(stem.parent)
    try:
        import pyarrow  # noqa: F401

        out = stem.with_suffix(".parquet")
        df.to_parquet(out, index=False)
    except ImportError:
        out = stem.with_suffix(".pkl")
        df.to_pickle(out)
    return out


def load_df(stem: str | Path) -> pd.DataFrame:
    stem = Path(stem)
    parquet, pkl = stem.with_suffix(".parquet"), stem.with_suffix(".pkl")
    if parquet.exists():
        return pd.read_parquet(parquet)
    if pkl.exists():
        return pd.read_pickle(pkl)
    raise FileNotFoundError(f"No dataframe found at {stem}(.parquet|.pkl)")


def save_json(obj: Any, path: str | Path) -> None:
    target = Path(path)
    ensure_dir(target.parent)
    tmp = target.with_suffix(target.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=_json_default)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, target)


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Not JSON serialisable: {type(o)}")


def save_pickle(obj: Any, path: str | Path) -> None:
    ensure_dir(Path(path).parent)
    with open(path, "wb") as fh:
        pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)


def load_pickle(path: str | Path) -> Any:
    with open(path, "rb") as fh:
        return pickle.load(fh)


@contextmanager
def timer(label: str, logger: logging.Logger | None = None) -> Iterator[None]:
    t0 = time.perf_counter()
    yield
    msg = f"{label}: {time.perf_counter() - t0:.1f}s"
    (logger or get_logger("timer")).info(msg)


def artifacts_dir(cfg: dict) -> Path:
    return ensure_dir(cfg["paths"]["artifacts_dir"])


def reports_dir(cfg: dict) -> Path:
    return ensure_dir(cfg["paths"]["reports_dir"])
