# Design document

One-page-ish record of the decisions behind the system, the trade-offs, and what I would change at scale.

## 1. Problem
Given a visitor's recent behaviour, return 10 items they are likely to engage with, within a single-digit
millisecond model budget, while still showing new/cold items often enough to learn about them.
Dataset: RetailRocket (2.76M events, 1.4M visitors, 235K items, 138 days). Most visitors are one-time, so
this is a **hard, sparse** benchmark: absolute metrics are small and that is expected.

## 2. Time is the split (no leakage)
```
t_min ─────────── T1 ─────────── T2 ─────────── t_max
      tower window     ranker window     test window
      (train tower)    (rank labels)     (offline eval + A/B ground truth)
```
* Tower trains on `ts < T1` only.
* Ranker candidates come from the **T1** index/features (what the tower knew at T1) and are labelled with what
  users did in `[T1, T2)`. The ranker therefore never sees candidates the tower overfit on.
* Serving/eval use features, histories and the index **as of T2**; ground truth is `ts >= T2`.
* Every statistic in `FeatureStore` is computed from `ts < cutoff`. `tests/test_data_pipeline.py` proves it:
  appending random future events must leave every feature bit-identical.
* Labels exclude items the user touched before the cutoff (discovery task; only ~2.7% of test pairs are repeats).
* Simplification: item category/price are treated as static (first observed value), which is leak-free for any
  later cutoff.

## 3. Stage 1 - two-tower retrieval
* **Item tower**: `[id emb | category emb | price-tier emb] -> MLP -> 64-d`, L2-normalised.
* **User tower**: recency-weighted pooling over the last 20 item representations (shared embedding tables) -> MLP.
  No user-ID embedding => new users work; 78% of test-window visitors are new, so this matters.
* **Cold items**: *ID dropout* (25%) zeroes the ID embedding during training so category/price must carry signal.
  At serving, unseen items get a zero ID vector plus content features -> meaningful embeddings.
* **Loss**: sampled softmax with in-batch negatives, **logQ correction** (popular items are over-represented as
  in-batch negatives), duplicate masking (same item twice in a batch is not a negative), plus uniform extra
  negatives of which only the **hardest 32** are kept.
* Validation: chronological hold-out (last 10% of tower window), Recall@100 over the full vocabulary with the
  user's history masked; early stopping on it.
* Index: Qdrant (cosine, HNSW). Local on-disk mode needs no server; `QDRANT_URL` switches to the server.
  Exact NumPy search is used offline so metrics are not polluted by ANN error; an exact fallback also serves
  if Qdrant is unreachable.
* CPU training optimization: the item-ID embedding table uses `sparse=True` with `torch.optim.SparseAdam`
  paired with dense `Adam` for MLP/category/price parameters (~4.8× faster per step on CPU with identical `state_dict`).
* **SVD-MF baseline** exposes the same encoder interface, so the whole pipeline also runs without PyTorch.

## 4. Stage 2 - LightGBM LambdaRank
20 features: item popularity/recency/conversion (point-in-time), user activity, and pair features (retrieval
score/rank, user-category affinity, price gap, same-category-as-last-item). One `pair_features()` function is
used for both training and serving => no train/serve skew. Graded labels: view 1, add-to-cart 2, purchase 3.
Groups = users; the validation split is by user so groups are never split.

## 5. Stage 3 - Thompson-sampling exploration
Honest naming: a **non-contextual Beta-Bernoulli bandit over items**, with a hierarchical prior
global -> category -> item, all on a realistic CTR scale (default prior mean 1%).
A first version used Beta(1,1) (prior CTR 50%), which made every uncertain item look equally great; a unit test
now guards the scale (`test_default_prior_is_on_a_realistic_ctr_scale`).
2 of 10 slots (positions 4 and 8) are filled with the highest Thompson sample from the *uncertain pool*
(cold items, or items with < 50 impressions) taken from ranker ranks 9-100. Exploit slots keep ranker order.
Click feedback enters via `POST /feedback`; impressions are logged when slates are served.
State backend is pluggable via `BANDIT_BACKEND`: `memory` (thread-safe in-process counters persisted atomically to
JSON on shutdown) or `redis` (`RedisBanditState` using five Redis hashes with `HINCRBY` / batched `HMGET` and
fail-open local fallback, enabling horizontal multi-worker scaling).

## 6. Why the cache sits where it does
Only the **ranked candidate list** is cached (key = model version + user). The bandit runs *after* the cache.
If the final slate were cached, exploration would be frozen for the TTL and `/feedback` would have no effect.
Redis failures fail open (in-memory fallback), and any exception in retrieval/ranking degrades to popularity.

## 7. Evaluation methodology
* **Offline**: Recall@10/50/100, NDCG@10, MRR@10, coverage, intra-list diversity, cold-item share/recall,
  cold-vs-warm user segments. Retrieval-stage Recall@100 is reported separately from the final slate.
* **Click simulator** (held-out behaviour, never the evaluated model): `P(click)=examination(pos) x relevance`,
  relevance from the user's real test-window interactions, plus a category-match and background probability.
  Good for **comparing** policies, not for forecasting absolute CTR.
* **A/B + CUPED**: random 50/50 assignment, SRM chi-square, Welch test naive vs CUPED, A/A false-positive check,
  power/MDE. CUPED's gain is `rho^2`; with ~0.2 clicks per user the outcome is noise-dominated, so the measured
  variance reduction is small (1-3%). That is a real property of sparse click metrics, not a bug; the
  implementation is verified against a synthetic case with rho=0.7 (-49%).
* **Off-policy evaluation**: IPS / SNIPS / doubly-robust from logs of a known randomised policy, checked against
  simulator ground truth. Intervals are wide for the deterministic ranker target, which is the honest outcome with
  this little reward signal.

## 8. Failure modes handled
Unknown user -> popularity; empty history -> popularity; Qdrant down -> NumPy index; Redis down -> memory cache;
Redis bandit unreachable -> in-memory bandit state; corrupt bandit snapshot -> fresh start warning;
ranker/retrieval exception -> popularity + `fallbacks` counter; bad input -> 422; readiness probe `/ready` -> 503 if uninitialized.

## 9. What changes at 100x scale
* Retrieval: Qdrant cluster with sharding/replicas, quantisation (scalar/PQ), per-segment filters, nightly tower
  retrain + blue/green index swap keyed by `model_version`.
* Features: move `FeatureStore` to an online store (Redis/Feast) fed by a stream (Kafka/Flink); keep the single
  `pair_features` contract and add skew monitoring.
* Bandit: already backed by Redis hashes (`BANDIT_BACKEND=redis`) for multi-worker sharing; add position-debiased updates
  and contextual priors (e.g. LinUCB / per-segment Beta priors).
* Ranker: batch-score with ONNX/Treelite; two-tower ranker distillation for latency.
* Experimentation: **implemented** — `evaluation/ab_cuped.py` delegates its statistical primitives directly to
  the bundled `interfex` experimentation engine (`interfex.estimators`, `interfex.diagnostics`), and
  `evaluation/interfex_suite.py` adds 4-world validation (`S0`–`S3`), cluster-quality refusal sweeps,
  always-valid `mSPRT` monitoring, Bonferroni/Holm/BH adjustments, and RetailRocket category-cluster
  `ICC`/`DEFF` sizing audits.

## 10. Known limitations
* Absolute metrics are low: sparse data, 78% new visitors, long tail (69% of items have <= 5 events).
* Simulator CTR depends on the click model's assumptions; treat uplift as relative evidence.
* Bandit does not use user context and does not debias position; in the 10-session static simulator, reserving 2 of 10
  slots for exploration neutralises LightGBM's +0.0001 CTR gain over two-tower alone (vs `single_stage`: -3.5%, p=0.459)
  even though LightGBM improves offline NDCG@10 by +26% (0.0116 -> 0.0146).
* Category/price are static; no image/text content features.
* Default Docker Compose runs 1 Uvicorn worker; switch `--workers N` safely when `BANDIT_BACKEND=redis` and the
  `FeatureStore` is moved out-of-process or shared via read-only mmap/Redis.
