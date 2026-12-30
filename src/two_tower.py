"""Stage 1 - Two-Tower candidate generation (PyTorch).

* Item tower : [item-id emb | category emb | price-tier emb] -> MLP -> 64-d, L2-normalised.
               ID dropout during training zeroes the ID embedding so content features must carry the
               signal -> brand-new (cold) items get meaningful vectors at serving time.
* User tower : recency-weighted pooling of the user's last-N item representations (shared embedding
               tables) -> MLP -> 64-d. No user-ID embedding, so unseen users work.
* Loss       : sampled softmax over in-batch negatives (with logQ popularity correction, duplicate
               masking) plus uniform extra negatives of which only the HARDEST `hard_k` are kept.
"""
from __future__ import annotations

import gc
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .features import CatalogTable
from .utils import ensure_dir, get_logger, load_json, save_json

log = get_logger("two_tower")

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # PyTorch is optional: retrieval.type=svd works without it
    torch = None


def require_torch() -> None:
    if torch is None:
        raise ImportError("PyTorch is required for retrieval.type=two_tower. Install it "
                          "(pip install torch) or run with --set retrieval.type=svd")


# ----------------------------------------------------------------------------- examples (numpy only)
def build_examples(events: pd.DataFrame, table: CatalogTable, hist_len: int, exclude_seen_targets: bool = True,
                   max_examples: int | None = None, seed: int = 0) -> dict[str, np.ndarray]:
    """Next-item examples: history = previous `hist_len` items of the same user, target = current item.

    Item references are catalog row + 1 (0 is padding). Consecutive repeats are collapsed. When
    `exclude_seen_targets` the target must be new to the user, matching the discovery-style evaluation.
    """
    ev = events.sort_values(["user_id", "ts"], kind="stable")
    u, ts = ev["user_id"].to_numpy(), ev["ts"].to_numpy()
    rows = table.row_of(ev["item_id"].to_numpy()) + 1
    keep = np.ones(len(u), dtype=bool)
    keep[1:] = ~((u[1:] == u[:-1]) & (rows[1:] == rows[:-1]))
    keep &= rows > 0
    u, ts, rows = u[keep], ts[keep], rows[keep]
    n = len(u)
    hist = np.zeros((n, hist_len), dtype=np.int32)
    for j in range(1, min(hist_len, n - 1) + 1):
        hist[j:, hist_len - j] = np.where(u[j:] == u[:-j], rows[:-j], 0)
    valid = hist[:, hist_len - 1] > 0
    if exclude_seen_targets:
        valid &= ~(hist == rows[:, None]).any(axis=1)
    idx = np.flatnonzero(valid)
    if max_examples and len(idx) > max_examples:
        idx = np.sort(np.random.default_rng(seed).choice(idx, max_examples, replace=False))
    return {"hist": hist[idx], "target": rows[idx].astype(np.int32), "ts": ts[idx]}


# ----------------------------------------------------------------------------- model (torch)
if torch is not None:

    class TwoTowerModel(nn.Module):
        def __init__(self, n_rows: int, n_vocab: int, n_cat: int, n_price: int, id_dim: int, cat_dim: int,
                     price_dim: int, hidden: int, dim: int, decay: float, sparse_id_emb: bool = False) -> None:
            super().__init__()
            # catalog-row (+1, 0 = pad) -> embedding indices; buffers travel with the state_dict
            self.register_buffer("row_id_idx", torch.zeros(n_rows + 1, dtype=torch.long))
            self.register_buffer("row_cat_idx", torch.zeros(n_rows + 1, dtype=torch.long))
            self.register_buffer("row_price_idx", torch.zeros(n_rows + 1, dtype=torch.long))
            self.id_emb = nn.Embedding(n_vocab + 1, id_dim, padding_idx=0, sparse=sparse_id_emb)
            self.cat_emb = nn.Embedding(n_cat + 1, cat_dim, padding_idx=0)
            self.price_emb = nn.Embedding(n_price + 1, price_dim, padding_idx=0)
            d_in = id_dim + cat_dim + price_dim
            self.item_mlp = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Linear(hidden, dim))
            self.user_mlp = nn.Sequential(nn.Linear(d_in + 1, hidden), nn.ReLU(), nn.Linear(hidden, dim))
            self.log_decay = math.log(decay)

        def _features(self, rows: "torch.Tensor", id_dropout: float = 0.0) -> "torch.Tensor":
            id_idx = self.row_id_idx[rows]
            if id_dropout > 0.0 and self.training:
                id_idx = id_idx.masked_fill(torch.rand(id_idx.shape, device=id_idx.device) < id_dropout, 0)
            return torch.cat([self.id_emb(id_idx), self.cat_emb(self.row_cat_idx[rows]),
                              self.price_emb(self.row_price_idx[rows])], dim=-1)

        def encode_items(self, rows: "torch.Tensor", id_dropout: float = 0.0) -> "torch.Tensor":
            return F.normalize(self.item_mlp(self._features(rows, id_dropout)), dim=-1)

        def encode_users(self, hist_rows: "torch.Tensor", id_dropout: float = 0.0) -> "torch.Tensor":
            feats = self._features(hist_rows, id_dropout)                         # (B, L, D)
            mask = (hist_rows > 0).float()                                         # (B, L)
            exps = torch.arange(hist_rows.shape[1] - 1, -1, -1, device=hist_rows.device, dtype=torch.float32)
            w = mask * torch.exp(exps * self.log_decay).unsqueeze(0)               # recent items weigh more
            w = w / w.sum(dim=1, keepdim=True).clamp_min(1e-6)
            pooled = (feats * w.unsqueeze(-1)).sum(dim=1)
            length = torch.log1p(mask.sum(dim=1, keepdim=True))
            return F.normalize(self.user_mlp(torch.cat([pooled, length], dim=-1)), dim=-1)

    def sampled_softmax_loss(u, v, pos_rows, logq_pos, ex_v=None, ex_rows=None, logq_ex: float = 0.0,
                             tau: float = 0.05, hard_k: int = 0):
        """In-batch + extra negatives, logQ-corrected, duplicate-masked, hardest extras only."""
        b = u.shape[0]
        logits = (u @ v.T) / tau - logq_pos.unsqueeze(0)                          # (B, B)
        same = pos_rows.unsqueeze(0) == pos_rows.unsqueeze(1)
        eye = torch.eye(b, dtype=torch.bool, device=u.device)
        logits = logits.masked_fill(same & ~eye, float("-inf"))                    # false negatives
        if ex_v is not None:
            raw = (u @ ex_v.T) / tau                                               # (B, E)
            raw = raw.masked_fill(ex_rows.unsqueeze(0) == pos_rows.unsqueeze(1), float("-inf"))
            if 0 < hard_k < raw.shape[1]:
                raw = raw.topk(hard_k, dim=1).values                               # hard negatives
            logits = torch.cat([logits, raw - logq_ex], dim=1)
        return F.cross_entropy(logits, torch.arange(b, device=u.device))

    @torch.no_grad()
    def _chunked_item_embeddings(model, rows1: np.ndarray, device, chunk: int = 8192) -> "torch.Tensor":
        outs = [model.encode_items(torch.from_numpy(rows1[s:s + chunk]).long().to(device))
                for s in range(0, len(rows1), chunk)]
        return torch.cat(outs) if outs else torch.zeros(0)

    @torch.no_grad()
    def _val_recall(model, val_hist, val_target, vocab_rows1, row2vpos, k, n_users, rng, device) -> float:
        model.eval()
        sel = rng.choice(len(val_target), min(n_users, len(val_target)), replace=False)
        emb = _chunked_item_embeddings(model, vocab_rows1, device)
        hits = 0
        for s in range(0, len(sel), 128):
            b = sel[s:s + 128]
            u = model.encode_users(torch.from_numpy(val_hist[b]).long().to(device))
            scores = u @ emb.T
            hp = torch.from_numpy(row2vpos[val_hist[b]]).long().to(device)
            ok = hp >= 0
            bi = torch.arange(len(b), device=device).unsqueeze(1).expand_as(hp)
            scores[bi[ok], hp[ok]] = float("-inf")                                  # never recommend history
            top = scores.topk(k, dim=1).indices
            tgt = torch.from_numpy(row2vpos[val_target[b]]).long().to(device)
            hits += int((top == tgt.unsqueeze(1)).any(dim=1).sum().item())
        model.train()
        return hits / max(len(sel), 1)


# ----------------------------------------------------------------------------- encoder
class TwoTowerEncoder:
    """Inference wrapper exposing the same interface as `SvdEncoder`."""

    name = "two_tower"

    def __init__(self, model, table: CatalogTable, hist_len: int, dim: int, init: dict) -> None:
        self.model, self.table, self.hist_len, self.dim, self.init = model, table, hist_len, dim, init
        self.model.eval()

    @torch.no_grad() if torch is not None else (lambda f: f)
    def encode_items(self, item_ids) -> np.ndarray:
        rows1 = self.table.row_of(item_ids) + 1
        dev = next(self.model.parameters()).device
        return _chunked_item_embeddings(self.model, rows1, dev).cpu().numpy().astype(np.float32)

    @torch.no_grad() if torch is not None else (lambda f: f)
    def encode_users(self, histories) -> np.ndarray:
        arr = np.zeros((len(histories), self.hist_len), dtype=np.int64)
        for n, hist in enumerate(histories):
            rows = self.table.row_of(hist) + 1
            rows = rows[rows > 0][-self.hist_len:]
            if len(rows):
                arr[n, self.hist_len - len(rows):] = rows
        dev = next(self.model.parameters()).device
        outs = [self.model.encode_users(torch.from_numpy(arr[s:s + 4096]).to(dev)).cpu().numpy()
                for s in range(0, len(arr), 4096)]
        return np.vstack(outs).astype(np.float32) if outs else np.zeros((0, self.dim), dtype=np.float32)

    def save(self, directory: str | Path) -> None:
        d = ensure_dir(directory)
        cpu_state = {k: v.detach().cpu() for k, v in self.model.state_dict().items()}
        torch.save(cpu_state, d / "model.pt")
        np.savez(d / "table.npz", item_ids=self.table.item_ids, cat_ids=self.table.cat_ids,
                 price_tier=self.table.price_tier, price=self.table.price)
        save_json({"init": self.init, "hist_len": self.hist_len, "dim": self.dim}, d / "meta.json")

    @staticmethod
    def load(directory: str | Path) -> "TwoTowerEncoder":
        require_torch()
        d = Path(directory)
        meta = load_json(d / "meta.json")
        z = np.load(d / "table.npz")
        table = CatalogTable(z["item_ids"], z["cat_ids"], z["price_tier"], z["price"])
        model = TwoTowerModel(**meta["init"])
        model.load_state_dict(torch.load(d / "model.pt", map_location="cpu", weights_only=True))
        return TwoTowerEncoder(model, table, meta["hist_len"], meta["dim"], meta["init"])


# ----------------------------------------------------------------------------- training
def fit_two_tower(events_tower: pd.DataFrame, catalog: pd.DataFrame, cfg: dict, seed: int = 42):
    """Train on the tower window. Returns (encoder, history)."""
    require_torch()
    t, hist_len = cfg["two_tower"], cfg["data"]["history_len"]
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if (t["device"] == "auto" and torch.cuda.is_available()) else
                          ("cpu" if t["device"] == "auto" else t["device"]))
    table = CatalogTable.from_df(catalog)
    n_rows = len(table)

    # vocabulary: items observed in the tower window get an ID embedding; everything else is UNK (0)
    counts = events_tower.groupby("item_id").size()
    vocab_rows = table.row_of(counts.index.to_numpy())
    vocab_rows = vocab_rows[vocab_rows >= 0]
    vocab_rows1 = vocab_rows + 1
    row_id_idx = np.zeros(n_rows + 1, dtype=np.int64)
    row_id_idx[vocab_rows1] = np.arange(1, len(vocab_rows1) + 1)
    row2vpos = np.full(n_rows + 1, -1, dtype=np.int64)
    row2vpos[vocab_rows1] = np.arange(len(vocab_rows1))
    uniq_cats = np.unique(table.cat_ids[table.cat_ids >= 0])
    cat_map = {int(c): i + 1 for i, c in enumerate(uniq_cats)}
    row_cat_idx = np.zeros(n_rows + 1, dtype=np.int64)
    row_cat_idx[1:] = [cat_map.get(int(c), 0) for c in table.cat_ids]
    row_price_idx = np.zeros(n_rows + 1, dtype=np.int64)
    row_price_idx[1:] = table.price_tier

    ex = build_examples(events_tower, table, hist_len, True, t["max_examples"], seed)
    order = np.argsort(ex["ts"], kind="stable")                    # chronological validation split
    n_val = max(int(len(order) * t["val_frac"]), 1)
    tr, va = order[:-n_val], order[-n_val:]
    hist_tr, tgt_tr = ex["hist"][tr], ex["target"][tr]
    hist_va, tgt_va = ex["hist"][va], ex["target"][va]
    del ex, order, tr, va
    gc.collect()
    log.info("two-tower examples: train=%d val=%d | vocab=%d items, %d categories",
             len(tgt_tr), len(tgt_va), len(vocab_rows1), len(uniq_cats))

    init = dict(n_rows=n_rows, n_vocab=len(vocab_rows1), n_cat=len(uniq_cats), n_price=int(table.price_tier.max()),
                id_dim=t["id_dim"], cat_dim=t["cat_dim"], price_dim=t["price_dim"], hidden=t["hidden"],
                dim=t["dim"], decay=t["history_decay"])
    # SparseAdam avoids touching inactive item-ID rows every step (~4.8x faster on CPU); state_dict is unchanged.
    model = TwoTowerModel(**init, sparse_id_emb=True)
    for name, arr in (("row_id_idx", row_id_idx), ("row_cat_idx", row_cat_idx), ("row_price_idx", row_price_idx)):
        getattr(model, name).copy_(torch.from_numpy(arr))
    model.to(device).train()
    opt_sparse = torch.optim.SparseAdam(model.id_emb.parameters(), lr=t["lr"])
    dense_params = [p for name, p in model.named_parameters() if not name.startswith("id_emb.")]
    opt_dense = torch.optim.Adam(dense_params, lr=t["lr"])

    freq = np.bincount(tgt_tr, minlength=n_rows + 1).astype(np.float64) + 1.0
    logq = torch.from_numpy(np.log(freq / freq.sum()).astype(np.float32)).to(device)
    neg_pool = vocab_rows1
    logq_ex = math.log(1.0 / len(neg_pool))

    best, best_state, bad, history = -1.0, None, 0, []
    bs = t["batch_size"]
    n_steps = max((len(tgt_tr) - bs) // bs + 1, 1)
    for epoch in range(t["epochs"]):
        perm = rng.permutation(len(tgt_tr))
        total, steps = 0.0, 0
        for s in range(0, len(perm) - bs + 1, bs):
            idx = perm[s:s + bs]
            h = torch.from_numpy(hist_tr[idx]).long().to(device)
            tg = torch.from_numpy(tgt_tr[idx]).long().to(device)
            u = model.encode_users(h, t["id_dropout"])
            v = model.encode_items(tg, t["id_dropout"])
            ex_v = ex_rows = None
            if t["extra_negatives"]:
                ex_rows = torch.from_numpy(rng.choice(neg_pool, t["extra_negatives"])).long().to(device)
                ex_v = model.encode_items(ex_rows, t["id_dropout"])
            loss = sampled_softmax_loss(u, v, tg, logq[tg], ex_v, ex_rows, logq_ex, t["temperature"], t["hard_k"])
            opt_dense.zero_grad(set_to_none=True)
            opt_sparse.zero_grad(set_to_none=True)
            loss.backward()
            opt_dense.step()
            opt_sparse.step()
            total, steps = total + float(loss.item()), steps + 1
            if steps % 100 == 0:
                log.info("epoch %d | step %d/%d | running loss %.4f", epoch + 1, steps, n_steps, total / steps)
        rec = _val_recall(model, hist_va, tgt_va, vocab_rows1, row2vpos, 100, t["val_users"], rng, device)
        history.append({"epoch": epoch + 1, "loss": total / max(steps, 1), "val_recall@100": rec})
        log.info("epoch %d | loss %.4f | val recall@100 %.4f", epoch + 1, total / max(steps, 1), rec)
        if rec > best:
            best, bad, best_state = rec, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad > t["patience"]:
                log.info("early stopping")
                break
        gc.collect()
    model.load_state_dict(best_state)
    model.cpu()
    return TwoTowerEncoder(model, table, hist_len, t["dim"], init), history
