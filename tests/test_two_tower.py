import tempfile
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

from src.data_pipeline import build_catalog, clean_events, compute_split, split_windows  # noqa: E402
from src.synthetic import generate_synthetic  # noqa: E402
from src.two_tower import TwoTowerEncoder, fit_two_tower  # noqa: E402
from tests.helpers import small_cfg  # noqa: E402


def _train():
    cfg = small_cfg(Path(tempfile.mkdtemp()))
    cfg["two_tower"].update(epochs=2, batch_size=128, extra_negatives=64, hard_k=16, val_users=200, hidden=64,
                            id_dim=16, cat_dim=8, price_dim=4, dim=32)
    ev, attrs = generate_synthetic(**cfg["data"]["synthetic"], seed=3)
    ev = clean_events(ev, cfg)
    cat = build_catalog(ev, attrs, cfg)
    split = compute_split(ev, cfg)
    tower = split_windows(ev, split)["tower"]
    enc, hist = fit_two_tower(tower, cat, cfg, 1)
    return cfg, ev, cat, tower, enc, hist


def test_two_tower_trains_and_embeddings_are_normalised():
    cfg, ev, cat, tower, enc, hist = _train()
    assert len(hist) >= 1 and np.isfinite([h["loss"] for h in hist]).all()
    emb = enc.encode_items(cat["item_id"].to_numpy())
    assert emb.shape == (len(cat), 32) and np.isfinite(emb).all()
    assert np.allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-4)
    users = [tower[tower.user_id == u]["item_id"].to_numpy()[-10:] for u in tower.user_id.unique()[:5]]
    uv = enc.encode_users(users + [np.zeros(0, dtype=np.int64)])
    assert uv.shape == (6, 32) and np.isfinite(uv).all()


def test_cold_items_get_content_based_embeddings():
    cfg, ev, cat, tower, enc, hist = _train()
    unseen = np.setdiff1d(cat["item_id"].to_numpy(), tower["item_id"].unique())
    assert len(unseen) > 0                                          # synthetic data has late-arriving items
    e = enc.encode_items(unseen[:20])
    assert np.isfinite(e).all() and np.allclose(np.linalg.norm(e, axis=1), 1.0, atol=1e-4)


def test_save_load_roundtrip():
    cfg, ev, cat, tower, enc, hist = _train()
    d = Path(tempfile.mkdtemp()) / "enc"
    enc.save(d)
    enc2 = TwoTowerEncoder.load(d)
    ids = cat["item_id"].to_numpy()[:50]
    assert np.allclose(enc.encode_items(ids), enc2.encode_items(ids), atol=1e-5)
