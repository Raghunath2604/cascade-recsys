# Master prompt - Two-Stage Behavioural Recommendation Engine (v2, combined)

> Use this prompt with an AI pair-programmer to rebuild or extend the project step by step.
> It merges the original brief with the corrections found while building it on real data.

Act as a Staff Machine Learning Engineer. Help me build an end-to-end, production-grade
**Two-Stage Behavioural Recommendation Engine with Exploration & A/B Experimentation** from scratch.
No monolithic notebooks. Python 3.11+, strict type hints, Pydantic v2 for API schemas, structured logging,
deterministic seeds, config-driven runs (YAML).

## 1. Dataset and splits
* Primary: **RetailRocket** (events: view / addtocart / transaction with timestamps; item properties with category
  and price). Provide Kaggle-CLI download **plus** a documented manual fallback (place files in `data/raw/`).
* Parse item properties (`categoryid`, price property `790`) in chunks; use first observed value (static, leak-free).
* Clean: drop bot-like visitors (>1,500 events), users with <2 events, duplicates. Validate schema in code.
* **Three strictly chronological windows**: tower-train / ranker-train / test. Compute every historical feature
  **point-in-time** (only `ts < cutoff`). Add an automated leakage test (appending future events must not change
  features). Labels = future interactions on items the user had not touched before the cutoff.

## 2. Stage 1 - Two-Tower retrieval (PyTorch)
* Item tower uses **content features** (category, price tier) + ID embedding with **ID dropout** so cold items get
  meaningful vectors. User tower = recency-weighted pooling over the last N items (no user-ID embedding).
* Loss: in-batch sampled softmax with **logQ correction**, duplicate masking and **hard-negative** selection.
* 64-d L2-normalised embeddings -> **Qdrant** (local on-disk mode or Docker server), top-100 per user, exclude seen.
* Chronological validation with Recall@100; early stopping. Keep an SVD-MF baseline with the same interface.

## 3. Stage 2 - LightGBM LambdaRank
* Candidates from the T1 tower/index, labels from the ranker window, **correct query groups per user**, graded
  labels. Features: item popularity/recency/conversion, user activity, retrieval score/rank, user-category affinity,
  price gap. **One feature function for training and serving.** Report feature importance.

## 4. Stage 3 - Exploration (honest naming)
* Thompson Sampling **Beta-Bernoulli** (non-contextual) with a **hierarchical prior** global -> category -> item on a
  realistic CTR scale (not Beta(1,1)). Fill N explore slots from an uncertain pool; exploit slots keep ranker order.
* `/feedback` endpoint updates counters in real time; impressions are logged when slates are served.

## 5. Serving
* FastAPI: `POST /recommend`, `POST /feedback`, `GET /health`, `GET /metrics` (Prometheus text).
* **Redis caches only the ranked candidate list; the bandit runs after the cache** (otherwise exploration freezes).
* Graceful degradation: Qdrant down -> exact NumPy index; Redis down -> in-memory cache; any pipeline error ->
  popularity fallback + counter. CPU-bound work off the event loop.
* Docker Compose: api + qdrant + redis + Streamlit UI; a `trainer` profile runs the pipeline.

## 6. Evaluation
* Offline: Recall@10/50/100, NDCG@10, MRR@10, catalog coverage, intra-list diversity, novelty, cold-item share and
  recall, cold-vs-warm user segments, retrieval-stage metrics separate from final slate metrics.
* **Ablation table**: popularity -> SVD-MF -> two-tower -> + LightGBM -> + bandit.
* **Click simulator built from held-out test-window behaviour** (position bias; never from the evaluated model).
* **A/B simulation**: random assignment, SRM check, naive vs **CUPED** Welch test (p-values, CIs, relative lift),
  A/A false-positive check, power/MDE analysis. Report the *measured* variance reduction honestly.
* **Off-policy evaluation**: IPS / SNIPS / doubly-robust from a known randomised logging policy, validated against
  simulator ground truth.
* Benchmark: p50/p95/p99 and QPS, **cached and uncached reported separately**, with hardware stated; in-process
  and HTTP modes.

## 7. Engineering standards
* Tests: leakage, schema, bandit math (posterior, concentration on the better arm, prior scale), metrics against
  hand-computed cases, CUPED variance reduction = rho^2, Welch vs SciPy, A/A rate, SRM, API contract, fallbacks.
* CI: pytest + lite smoke + full-stack smoke. README with Mermaid diagram, benchmark and ablation tables, a design
  doc with trade-offs, limitations and a 100x scaling plan.
* **Never write placeholder code. Build step by step and verify each step on real data before moving on.**

## 8. Execution plan
1. Config + data pipeline (verify schema and window stats on real data).
2. Feature store + leakage tests.  3. Retriever + index.  4. Ranker.  5. Bandit + cache + service.
6. Simulator, offline metrics, ablation, A/B + CUPED, OPE.  7. API, UI, Docker, benchmark.  8. Tests, CI, docs.
