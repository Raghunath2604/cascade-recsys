import tempfile
import time
from pathlib import Path

import numpy as np
import pytest

from src.cache import MemoryCache, make_cache
from src.features import FeatureStore
from src.simulator import ReplayClickModel
from src.vector_index import NumpyIndex, retrieve, retrieve_batch
from tests.helpers import lite_stack


def test_memory_cache_ttl_and_lru():
    c = MemoryCache(ttl=0.05, max_items=2)
    c.set("a", 1)
    assert c.get("a") == 1
    time.sleep(0.08)
    assert c.get("a") is None
    c = MemoryCache(ttl=60, max_items=2)
    c.set("a", 1)
    c.set("b", 2)
    c.get("a")
    c.set("c", 3)
    assert c.get("b") is None and c.get("a") == 1 and c.get("c") == 3


def test_redis_unreachable_falls_back_to_memory():
    c = make_cache({"backend": "redis", "url": "redis://127.0.0.1:1/0", "ttl_seconds": 5, "max_items": 10})
    assert c.backend == "memory"


def test_numpy_index_matches_brute_force_and_excludes_seen():
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(500, 16)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    ids = np.arange(1000, 1500)
    idx = NumpyIndex(ids, emb)
    q = emb[7]
    got, sc = idx.search(q, 10)
    assert list(got) == list(ids[np.argsort(-(emb @ q))[:10]]) and (np.diff(sc) <= 1e-6).all()
    seen = got[:3]
    got2, _ = retrieve(idx, q, 10, seen)
    assert not set(got2) & set(seen) and len(got2) == 10
    batch = retrieve_batch(idx, emb[:5], 10, [np.zeros(0, dtype=np.int64)] * 5)
    assert batch[0][0][0] == ids[0]


def test_numpy_index_save_load():
    d = Path(tempfile.mkdtemp()) / "i.npz"
    emb = np.eye(4, dtype=np.float32)
    NumpyIndex(np.arange(4), emb).save(d)
    assert np.array_equal(NumpyIndex.load(d).emb, emb)


def test_qdrant_local_matches_exact_search():
    pytest.importorskip("qdrant_client")
    from src.vector_index import QdrantIndex

    rng = np.random.default_rng(1)
    emb = rng.normal(size=(300, 16)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    ids = np.arange(5000, 5300)
    q = {"mode": "local", "path": str(Path(tempfile.mkdtemp()) / "q"), "url": "", "hnsw_m": 16,
         "hnsw_ef_construct": 64, "hnsw_ef": 64}
    qi = QdrantIndex(q, "t", 16).build(ids, emb)
    exact, _ = NumpyIndex(ids, emb).search(emb[3], 10)
    got, _ = qi.search(emb[3], 10)
    assert len(set(got.tolist()) & set(exact.tolist())) >= 9 and len(qi) == 300


def test_click_model_relevance_ordering_and_position_bias():
    cfg = lite_stack()
    store = FeatureStore.load(Path(cfg["paths"]["artifacts_dir"]) / "store_T2.pkl")
    items = store.catalog_items()
    u = 42
    cm = ReplayClickModel({u: {int(items[0]): 3, int(items[1]): 1}}, store, cfg)
    p = cm.relevance(u, np.array([items[0], items[1], items[2]]))
    assert p[0] > p[1] > 0 and p[2] <= cm.p_cat
    probs = cm.click_probs(u, np.array([items[0]] * 5))
    assert (np.diff(probs) < 0).all()                                # position bias
    rng = np.random.default_rng(0)
    rate = np.mean([cm.sample_clicks(u, np.array([items[0]]), rng)[0] for _ in range(4000)])
    assert abs(rate - cm.rel[3]) < 0.04
