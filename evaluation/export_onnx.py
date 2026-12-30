"""Export trained PyTorch Two-Tower encoders to ONNX and verify parity + CPU latency vs PyTorch.

Production motivation: ONNX Runtime removes Python/PyTorch autograd overhead on online user-tower
inference, enabling portable C++/Rust/Triton serving with deterministic numerical parity checks.

Usage:
    python -m evaluation.export_onnx
    python -m src.cli export-onnx
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from src.features import FeatureStore
from src.two_tower import TwoTowerEncoder
from src.utils import artifacts_dir, ensure_dir, get_logger, load_config, parse_overrides, reports_dir, save_json

log = get_logger("onnx")


def _bench(fn, iters: int) -> dict[str, float]:
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1e3)
    return {
        "p50_ms": float(np.percentile(times, 50)),
        "p95_ms": float(np.percentile(times, 95)),
        "p99_ms": float(np.percentile(times, 99)),
        "mean_ms": float(np.mean(times)),
    }


def export_and_verify(cfg: dict, n_warmup: int = 20, n_iters: int = 300) -> dict:
    import onnxruntime as ort
    import torch

    art = artifacts_dir(cfg)
    enc = TwoTowerEncoder.load(art / "encoder_two_tower")
    model = enc.model.cpu().eval()
    onnx_dir = ensure_dir(art / "onnx")
    user_onnx = onnx_dir / "user_tower.onnx"
    item_onnx = onnx_dir / "item_tower.onnx"

    class _UserWrapper(torch.nn.Module):
        def __init__(self, inner) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, hist_rows: torch.Tensor) -> torch.Tensor:
            return self.inner.encode_users(hist_rows, id_dropout=0.0)

    class _ItemWrapper(torch.nn.Module):
        def __init__(self, inner) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, rows: torch.Tensor) -> torch.Tensor:
            return self.inner.encode_items(rows, id_dropout=0.0)

    u_wrap = _UserWrapper(model).eval()
    i_wrap = _ItemWrapper(model).eval()
    dummy_hist = torch.zeros((1, enc.hist_len), dtype=torch.long)
    dummy_rows = torch.ones((1,), dtype=torch.long)

    # Use legacy TorchScript exporter (opset 18) for clean dynamic-batch CPU inference graphs.
    export_kw = {"opset_version": 18, "do_constant_folding": True}
    try:
        torch.onnx.export(
            u_wrap, (dummy_hist,), str(user_onnx),
            input_names=["hist_rows"], output_names=["user_emb"],
            dynamic_axes={"hist_rows": {0: "batch"}, "user_emb": {0: "batch"}},
            dynamo=False, **export_kw,
        )
        torch.onnx.export(
            i_wrap, (dummy_rows,), str(item_onnx),
            input_names=["item_rows"], output_names=["item_emb"],
            dynamic_axes={"item_rows": {0: "batch"}, "item_emb": {0: "batch"}},
            dynamo=False, **export_kw,
        )
    except TypeError:
        torch.onnx.export(
            u_wrap, (dummy_hist,), str(user_onnx),
            input_names=["hist_rows"], output_names=["user_emb"],
            dynamic_axes={"hist_rows": {0: "batch"}, "user_emb": {0: "batch"}},
            **export_kw,
        )
        torch.onnx.export(
            i_wrap, (dummy_rows,), str(item_onnx),
            input_names=["item_rows"], output_names=["item_emb"],
            dynamic_axes={"item_rows": {0: "batch"}, "item_emb": {0: "batch"}},
            **export_kw,
        )

    store = FeatureStore.load(art / "store_T2.pkl")
    sample_users = [u for u in store.user_index if len(store.history(u, enc.hist_len)) >= 3][:64]
    hist_np = np.zeros((len(sample_users), enc.hist_len), dtype=np.int64)
    for n, uid in enumerate(sample_users):
        rows = enc.table.row_of(store.history(uid, enc.hist_len)) + 1
        rows = rows[rows > 0][-enc.hist_len:]
        if len(rows):
            hist_np[n, enc.hist_len - len(rows):] = rows
    item_rows_np = (enc.table.row_of(store.catalog_items()[:64]) + 1).astype(np.int64)

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    u_sess = ort.InferenceSession(str(user_onnx), sess_options=so, providers=["CPUExecutionProvider"])
    i_sess = ort.InferenceSession(str(item_onnx), sess_options=so, providers=["CPUExecutionProvider"])

    with torch.no_grad():
        u_pt = u_wrap(torch.from_numpy(hist_np)).numpy()
        i_pt = i_wrap(torch.from_numpy(item_rows_np)).numpy()
    u_ort = u_sess.run(None, {"hist_rows": hist_np})[0]
    i_ort = i_sess.run(None, {"item_rows": item_rows_np})[0]

    u_max_diff = float(np.max(np.abs(u_pt - u_ort)))
    i_max_diff = float(np.max(np.abs(i_pt - i_ort)))

    single_h_np = hist_np[:1]
    single_h_pt = torch.from_numpy(single_h_np)
    for _ in range(n_warmup):
        with torch.no_grad():
            u_wrap(single_h_pt)
        u_sess.run(None, {"hist_rows": single_h_np})

    def run_pt() -> None:
        with torch.no_grad():
            u_wrap(single_h_pt)

    def run_ort() -> None:
        u_sess.run(None, {"hist_rows": single_h_np})

    pt_lat = _bench(run_pt, n_iters)
    ort_lat = _bench(run_ort, n_iters)

    report = {
        "user_tower_onnx_bytes": int(Path(user_onnx).stat().st_size),
        "item_tower_onnx_bytes": int(Path(item_onnx).stat().st_size),
        "user_tower_max_abs_diff": u_max_diff,
        "item_tower_max_abs_diff": i_max_diff,
        "parity_ok": bool(u_max_diff < 1e-4 and i_max_diff < 1e-4),
        "n_iters": n_iters,
        "pytorch_user_tower_cpu": pt_lat,
        "onnxruntime_user_tower_cpu": ort_lat,
        "speedup_p50": float(pt_lat["p50_ms"] / max(ort_lat["p50_ms"], 1e-9)),
        "speedup_p95": float(pt_lat["p95_ms"] / max(ort_lat["p95_ms"], 1e-9)),
    }
    save_json(report, reports_dir(cfg) / "onnx_export.json")
    log.info(
        "ONNX export verified | user max|diff|=%.2e item max|diff|=%.2e | "
        "PyTorch p50=%.3fms -> ONNX p50=%.3fms (%.2fx speedup)",
        u_max_diff, i_max_diff, pt_lat["p50_ms"], ort_lat["p50_ms"], report["speedup_p50"],
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    a = ap.parse_args()
    export_and_verify(load_config(a.config, parse_overrides(a.overrides)))


if __name__ == "__main__":
    main()
