
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_pipeline import (
    assert_chronological,
    build_catalog,
    clean_events,
    compute_split,
    split_windows,
    validate_schema,
)
from src.features import CatalogTable, FeatureStore, positives_by_user
from src.synthetic import generate_synthetic
from src.two_tower import build_examples
from tests.helpers import small_cfg

CFG = small_cfg(Path(tempfile.mkdtemp()))


def _data():
    ev, attrs = generate_synthetic(**CFG["data"]["synthetic"], seed=3)
    ev = clean_events(ev, CFG)
    return ev, build_catalog(ev, attrs, CFG)


def test_schema_validates_and_catches_errors():
    ev, cat = _data()
    validate_schema(ev, cat)
    bad = ev.copy()
    bad.loc[bad.index[0], "etype"] = 7
    try:
        validate_schema(bad, cat)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
    try:
        validate_schema(ev.iloc[::-1], cat)
        raise AssertionError("expected ValueError (unsorted)")
    except ValueError:
        pass


def test_windows_are_disjoint_ordered_and_complete():
    ev, _ = _data()
    split = compute_split(ev, CFG)
    assert_chronological(split)
    w = split_windows(ev, split)
    assert w["tower"]["ts"].max() < split["T1"] <= w["ranker"]["ts"].min()
    assert w["ranker"]["ts"].max() < split["T2"] <= w["test"]["ts"].min()
    assert sum(len(v) for v in w.values()) == len(ev)


def test_features_never_use_future_events():
    """Leakage test: appending events at/after the cutoff must not change any feature."""
    ev, cat = _data()
    split = compute_split(ev, CFG)
    cutoff = split["T2"]
    a = FeatureStore.build(ev, cat, cutoff, CFG)
    rng = np.random.default_rng(0)
    fut = ev.sample(3000, random_state=1).copy()
    fut["ts"] = rng.integers(cutoff, cutoff + 10 ** 9, len(fut))
    fut["item_id"] = rng.choice(ev["item_id"].unique(), len(fut))
    ev2 = pd.concat([ev, fut]).sort_values("ts", kind="stable").reset_index(drop=True)
    b = FeatureStore.build(ev2, cat, cutoff, CFG)
    assert np.array_equal(a.item_mat, b.item_mat, equal_nan=True)
    assert np.array_equal(a.user_mat, b.user_mat, equal_nan=True)
    assert list(a.pop_order[:50]) == list(b.pop_order[:50])
    uid = next(iter(a.user_index))
    assert np.array_equal(a.history(uid, 20), b.history(uid, 20))


def test_positives_exclude_seen_items_and_use_only_future_window():
    ev, cat = _data()
    split = compute_split(ev, CFG)
    store = FeatureStore.build(ev, cat, split["T2"], CFG)
    test = split_windows(ev, split)["test"]
    pos = positives_by_user(test, CFG["labels"], store, True)
    test_pairs = set(zip(test["user_id"], test["item_id"]))
    for u, items in list(pos.items())[:200]:
        seen = set(store.seen_items(u).tolist())
        for i, g in items.items():
            assert i not in seen and (u, i) in test_pairs and g in (1, 2, 3)


def test_pair_features_shape_and_finite_scores():
    ev, cat = _data()
    split = compute_split(ev, CFG)
    store = FeatureStore.build(ev, cat, split["T2"], CFG)
    uid = next(iter(store.user_index))
    cands = store.pop_order[:20]
    X = store.pair_features(uid, cands, np.linspace(1, 0, 20))
    assert X.shape[0] == 20 and np.isfinite(X[:, -5]).all()


def test_two_tower_examples_are_leak_free():
    ev, cat = _data()
    split = compute_split(ev, CFG)
    table = CatalogTable.from_df(cat)
    ex = build_examples(split_windows(ev, split)["tower"], table, 10, True)
    h, t = ex["hist"], ex["target"]
    assert len(t) > 100
    assert not (h == t[:, None]).any(axis=1).any()               # target is always new to the user
    assert ((h[:, :-1] == 0) | (h[:, 1:] > 0)).all()             # right-aligned history, padding on the left
