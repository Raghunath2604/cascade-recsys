"""Data pipeline: download -> clean -> catalog -> chronological split -> validated parquet.

Canonical schemas
-----------------
events  : ts (int64 ms) | user_id (int64) | item_id (int64) | etype (int8: 0 view, 1 addtocart, 2 transaction)
catalog : item_id | category_id (-1 unknown) | price (NaN unknown) | price_tier (0 unknown, 1..B)

Windows (no overlap, strictly chronological):
    tower  : ts <  T1
    ranker : T1 <= ts < T2
    test   : ts >= T2
"""
from __future__ import annotations

import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .synthetic import generate_synthetic
from .utils import DAY_MS, ensure_dir, get_logger, load_df, load_json, save_df, save_json, timer

log = get_logger("data")
ETYPE = {"view": 0, "addtocart": 1, "transaction": 2}
CATEGORY_PROPERTY = "categoryid"
MANUAL_HELP = (
    "Could not download RetailRocket automatically. Manual fallback:\n"
    "  1. Download https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset (archive.zip)\n"
    "  2. Unzip it so that data/raw/ contains events.csv, item_properties_part1.csv, "
    "item_properties_part2.csv and category_tree.csv\n"
    "  3. Re-run: python -m src.cli prepare"
)


# ----------------------------------------------------------------------------- download / load
def raw_files_present(raw_dir: Path) -> bool:
    return (raw_dir / "events.csv").exists() and any(raw_dir.glob("item_properties_part*.csv"))


def download_retailrocket(raw_dir: str | Path, dataset: str) -> None:
    """Fetch the dataset with the Kaggle CLI/API; raise with manual instructions on failure."""
    raw_dir = ensure_dir(raw_dir)
    zips = list(raw_dir.glob("*.zip"))
    if zips and not raw_files_present(raw_dir):
        log.info("Extracting %s", zips[0])
        with zipfile.ZipFile(zips[0]) as zf:
            zf.extractall(raw_dir)
    if raw_files_present(raw_dir):
        return
    try:
        subprocess.run(["kaggle", "datasets", "download", "-d", dataset, "-p", str(raw_dir), "--unzip"],
                       check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(MANUAL_HELP) from exc
    if not raw_files_present(raw_dir):
        raise RuntimeError(MANUAL_HELP)


def load_retailrocket_events(raw_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(raw_dir / "events.csv", usecols=["timestamp", "visitorid", "event", "itemid"])
    df = df.rename(columns={"timestamp": "ts", "visitorid": "user_id", "itemid": "item_id"})
    df["etype"] = df["event"].map(ETYPE).astype("float")
    df = df.dropna(subset=["etype"]).drop(columns="event")
    df["etype"] = df["etype"].astype("int8")
    return df.astype({"ts": "int64", "user_id": "int64", "item_id": "int64"})


def parse_item_properties(raw_dir: Path, price_property: str) -> pd.DataFrame:
    """Return item_id, category_id, price using the FIRST observed value per item.

    Using the earliest value keeps attributes point-in-time safe for any later cutoff
    (documented simplification: category/price are treated as static).
    """
    frames = []
    for part in sorted(raw_dir.glob("item_properties_part*.csv")):
        for chunk in pd.read_csv(part, chunksize=3_000_000, dtype={"property": "string", "value": "string"}):
            frames.append(chunk[chunk["property"].isin([CATEGORY_PROPERTY, price_property])])
    props = pd.concat(frames, ignore_index=True).sort_values("timestamp", kind="stable")
    cat = (props[props["property"] == CATEGORY_PROPERTY].drop_duplicates("itemid", keep="first")
           [["itemid", "value"]].rename(columns={"itemid": "item_id", "value": "category_id"}))
    cat["category_id"] = pd.to_numeric(cat["category_id"], errors="coerce")
    price = props[props["property"] == price_property].drop_duplicates("itemid", keep="first").copy()
    price["price"] = pd.to_numeric(price["value"].str.lstrip("n"), errors="coerce")
    price = price[["itemid", "price"]].rename(columns={"itemid": "item_id"})
    attrs = cat.merge(price, on="item_id", how="outer")
    return attrs.astype({"item_id": "int64"})


# ----------------------------------------------------------------------------- cleaning
def clean_events(events: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    d = cfg["data"]
    ev = events.dropna(subset=["ts", "user_id", "item_id", "etype"]).drop_duplicates()
    counts = ev.groupby("user_id").size()
    keep = counts[(counts >= d["min_user_events"]) & (counts <= d["max_events_per_user"])].index
    n_bots = int((counts > d["max_events_per_user"]).sum())
    ev = ev[ev["user_id"].isin(keep)]
    ev = ev.sort_values(["ts", "user_id", "item_id"], kind="stable").reset_index(drop=True)
    log.info("clean: kept %d events / %d users (dropped %d bot-like users)", len(ev), ev["user_id"].nunique(), n_bots)
    return ev.astype({"ts": "int64", "user_id": "int64", "item_id": "int64", "etype": "int8"})


def build_catalog(events: pd.DataFrame, attrs: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    items = pd.DataFrame({"item_id": np.sort(events["item_id"].unique())})
    cat = items.merge(attrs, on="item_id", how="left")
    cat["category_id"] = cat["category_id"].fillna(-1).astype("int64")
    known = (cat["price"].notna() & (cat["price"] > 0)).to_numpy()
    tier = np.zeros(len(cat), dtype="int16")
    bins = int(cfg["data"]["price_bins"])
    if known.sum() >= bins:
        q = pd.qcut(cat.loc[known, "price"].rank(method="first"), bins, labels=False)
        tier[known] = q.to_numpy().astype("int16") + 1
    cat["price_tier"] = tier
    return cat[["item_id", "category_id", "price", "price_tier"]]


# ----------------------------------------------------------------------------- split
def compute_split(events: pd.DataFrame, cfg: dict) -> dict:
    s = cfg["data"]["split"]
    lo, hi = int(events["ts"].min()), int(events["ts"].max())
    span = hi - lo
    t1 = lo + int(span * s["tower_frac"])
    t2 = lo + int(span * (s["tower_frac"] + s["ranker_frac"]))
    split = {"t_min": lo, "T1": t1, "T2": t2, "t_max": hi}
    assert_chronological(split)
    return split


def assert_chronological(split: dict) -> None:
    if not (split["t_min"] < split["T1"] < split["T2"] <= split["t_max"]):
        raise ValueError(f"Split is not strictly chronological: {split}")


def window(events: pd.DataFrame, lo: int | None, hi: int | None) -> pd.DataFrame:
    """Events with lo <= ts < hi (None = unbounded)."""
    mask = np.ones(len(events), dtype=bool)
    if lo is not None:
        mask &= events["ts"].to_numpy() >= lo
    if hi is not None:
        mask &= events["ts"].to_numpy() < hi
    return events.loc[mask]


def split_windows(events: pd.DataFrame, split: dict) -> dict[str, pd.DataFrame]:
    return {"tower": window(events, None, split["T1"]),
            "ranker": window(events, split["T1"], split["T2"]),
            "test": window(events, split["T2"], None)}


# ----------------------------------------------------------------------------- validation
def validate_schema(events: pd.DataFrame, catalog: pd.DataFrame) -> None:
    """Raise ValueError on any schema / integrity violation."""
    need_e = {"ts": "int64", "user_id": "int64", "item_id": "int64", "etype": "int8"}
    for col, dtype in need_e.items():
        if col not in events.columns:
            raise ValueError(f"events missing column {col}")
        if str(events[col].dtype) != dtype:
            raise ValueError(f"events.{col} has dtype {events[col].dtype}, expected {dtype}")
    if events[list(need_e)].isna().any().any():
        raise ValueError("events contain nulls")
    if not events["etype"].isin([0, 1, 2]).all():
        raise ValueError("events.etype must be in {0,1,2}")
    if not events["ts"].is_monotonic_increasing:
        raise ValueError("events must be sorted by ts")
    for col in ["item_id", "category_id", "price", "price_tier"]:
        if col not in catalog.columns:
            raise ValueError(f"catalog missing column {col}")
    if catalog["item_id"].duplicated().any():
        raise ValueError("catalog item_id must be unique")
    missing = set(events["item_id"].unique()) - set(catalog["item_id"])
    if missing:
        raise ValueError(f"{len(missing)} event items are missing from the catalog")


def describe(events: pd.DataFrame, catalog: pd.DataFrame, split: dict) -> dict:
    wins = split_windows(events, split)
    mix = events["etype"].value_counts().sort_index()
    return {
        "events": int(len(events)), "users": int(events["user_id"].nunique()),
        "items": int(events["item_id"].nunique()),
        "days": round((split["t_max"] - split["t_min"]) / DAY_MS, 1),
        "event_mix": {"view": int(mix.get(0, 0)), "addtocart": int(mix.get(1, 0)), "transaction": int(mix.get(2, 0))},
        "items_with_category": float((catalog["category_id"] >= 0).mean()),
        "items_with_price": float((catalog["price_tier"] > 0).mean()),
        "window_events": {k: int(len(v)) for k, v in wins.items()},
        "window_users": {k: int(v["user_id"].nunique()) for k, v in wins.items()},
        "sparsity": float(1 - len(events.drop_duplicates(["user_id", "item_id"])) /
                          (events["user_id"].nunique() * events["item_id"].nunique())),
    }


# ----------------------------------------------------------------------------- orchestration
def prepare(cfg: dict) -> dict:
    d = cfg["data"]
    proc = ensure_dir(cfg["paths"]["processed_dir"])
    if d["source"] == "synthetic":
        events, attrs = generate_synthetic(**d["synthetic"], seed=cfg["seed"])
    elif d["source"] == "retailrocket":
        raw = Path(cfg["paths"]["raw_dir"])
        if not raw_files_present(raw):
            download_retailrocket(raw, d["kaggle_dataset"])
        with timer("load events", log):
            events = load_retailrocket_events(raw)
        with timer("parse item properties", log):
            attrs = parse_item_properties(raw, d["price_property"])
    else:
        raise ValueError(f"Unknown data.source {d['source']}")
    events = clean_events(events, cfg)
    catalog = build_catalog(events, attrs, cfg)
    validate_schema(events, catalog)
    split = compute_split(events, cfg)
    save_df(events, proc / "events")
    save_df(catalog, proc / "catalog")
    save_json(split, proc / "split.json")
    stats = describe(events, catalog, split)
    save_json(stats, proc / "data_report.json")
    log.info("data report: %s", stats)
    return stats


def load_processed(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    proc = Path(cfg["paths"]["processed_dir"])
    return load_df(proc / "events"), load_df(proc / "catalog"), load_json(proc / "split.json")
