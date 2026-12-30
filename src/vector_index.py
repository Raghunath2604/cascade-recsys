"""Vector search: Qdrant (local on-disk or server) with an exact NumPy fallback.

All embeddings are L2-normalised, so cosine == dot product. `retrieve*` helpers over-fetch
and filter out items the user has already seen.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .utils import ensure_dir, get_logger

log = get_logger("index")
_CLIENTS: dict[str, object] = {}


class NumpyIndex:
    backend = "numpy"

    def __init__(self, ids: np.ndarray, emb: np.ndarray) -> None:
        self.ids = np.asarray(ids, dtype=np.int64)
        self.emb = np.ascontiguousarray(emb, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.ids)

    def search(self, vec: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        scores = self.emb @ np.asarray(vec, dtype=np.float32)
        return self._top(scores, k)

    def _top(self, scores: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        k = min(k, len(scores))
        part = np.argpartition(-scores, k - 1)[:k]
        part = part[np.argsort(-scores[part], kind="stable")]
        return self.ids[part], scores[part]

    def search_batch(self, vecs: np.ndarray, k: int, chunk: int = 256) -> list[tuple[np.ndarray, np.ndarray]]:
        out = []
        for s in range(0, len(vecs), chunk):
            scores = np.asarray(vecs[s:s + chunk], dtype=np.float32) @ self.emb.T
            out.extend(self._top(row, k) for row in scores)
        return out

    def save(self, path: str | Path) -> None:
        ensure_dir(Path(path).parent)
        np.savez(path, ids=self.ids, emb=self.emb)

    @staticmethod
    def load(path: str | Path) -> "NumpyIndex":
        z = np.load(path)
        return NumpyIndex(z["ids"], z["emb"])


def _qdrant_client(qcfg: dict):
    from qdrant_client import QdrantClient  # imported lazily: optional dependency

    url = os.getenv("QDRANT_URL") or (qcfg["url"] if qcfg["mode"] == "server" else None)
    key = url or str(Path(qcfg["path"]).resolve())
    if key not in _CLIENTS:
        _CLIENTS[key] = QdrantClient(url=url, timeout=30.0) if url else QdrantClient(path=str(ensure_dir(qcfg["path"])))
    return _CLIENTS[key]


class QdrantIndex:
    backend = "qdrant"

    def __init__(self, qcfg: dict, collection: str, dim: int) -> None:
        self.qcfg, self.collection, self.dim = qcfg, collection, dim
        self.client = _qdrant_client(qcfg)

    def exists(self) -> bool:
        try:
            return bool(self.client.collection_exists(self.collection))
        except Exception:
            return False

    def build(self, ids: np.ndarray, emb: np.ndarray) -> "QdrantIndex":
        from qdrant_client import models

        if self.exists():
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=models.VectorParams(size=self.dim, distance=models.Distance.COSINE),
            hnsw_config=models.HnswConfigDiff(m=self.qcfg["hnsw_m"], ef_construct=self.qcfg["hnsw_ef_construct"]),
        )
        self.client.upload_collection(collection_name=self.collection, vectors=np.asarray(emb, dtype=np.float32),
                                      ids=[int(i) for i in ids], batch_size=1024)
        return self

    def __len__(self) -> int:
        return int(self.client.count(self.collection, exact=True).count)

    def search(self, vec: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        from qdrant_client import models

        res = self.client.query_points(
            collection_name=self.collection, query=np.asarray(vec, dtype=np.float32).tolist(), limit=k,
            search_params=models.SearchParams(hnsw_ef=self.qcfg["hnsw_ef"]), with_payload=False)
        pts = res.points
        return np.array([p.id for p in pts], dtype=np.int64), np.array([p.score for p in pts], dtype=np.float32)

    def search_batch(self, vecs: np.ndarray, k: int) -> list[tuple[np.ndarray, np.ndarray]]:
        return [self.search(v, k) for v in vecs]


# ----------------------------------------------------------------------------- build / load
def index_path(cfg: dict, name: str) -> Path:
    return Path(cfg["paths"]["artifacts_dir"]) / f"index_{name}.npz"


def build_indexes(cfg: dict, name: str, item_ids: np.ndarray, emb: np.ndarray, serving: bool) -> None:
    """Always persist the exact NumPy index; additionally build Qdrant when it is the serving backend."""
    NumpyIndex(item_ids, emb).save(index_path(cfg, name))
    if serving and cfg["retrieval"]["serving_backend"] == "qdrant":
        q = cfg["retrieval"]["qdrant"]
        QdrantIndex(q, f"{q['collection_prefix']}_{name}", emb.shape[1]).build(item_ids, emb)
        log.info("Qdrant collection %s_%s built (%d vectors)", q["collection_prefix"], name, len(item_ids))


def load_index(cfg: dict, name: str, backend: str, dim: int):
    if backend == "qdrant":
        q = cfg["retrieval"]["qdrant"]
        try:
            idx = QdrantIndex(q, f"{q['collection_prefix']}_{name}", dim)
            if idx.exists():
                return idx
            log.warning("Qdrant collection missing; falling back to NumPy index")
        except Exception as exc:  # noqa: BLE001 - serving must degrade, not crash
            log.warning("Qdrant unavailable (%s); falling back to NumPy index", exc)
    return NumpyIndex.load(index_path(cfg, name))


def retrieve(index, vec: np.ndarray, k: int, seen: np.ndarray | None = None, cap: int = 500):
    extra = 0 if seen is None else min(len(seen), cap)
    ids, sc = index.search(vec, k + extra)
    if seen is not None and len(seen):
        keep = ~np.isin(ids, seen)
        ids, sc = ids[keep], sc[keep]
    return ids[:k], sc[:k]


def retrieve_batch(index, vecs: np.ndarray, k: int, seens: list[np.ndarray], cap: int = 500):
    extra = min(max((len(s) for s in seens), default=0), cap)
    raw = index.search_batch(vecs, k + extra)
    out = []
    for (ids, sc), seen in zip(raw, seens):
        if len(seen):
            keep = ~np.isin(ids, seen)
            ids, sc = ids[keep], sc[keep]
        out.append((ids[:k], sc[:k]))
    return out
