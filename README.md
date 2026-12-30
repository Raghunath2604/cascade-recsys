# Cascade RecSys × Interfex — Production Two-Stage Recommender & Interference-Aware Experimentation Platform

End-to-end, config-driven e-commerce recommendation & experimentation system combining **Shelfwise (Cascade RecSys)** and **Interfex** on real **RetailRocket** data:
**PyTorch Two-Tower retrieval (Qdrant HNSW) → LightGBM LambdaRank → Thompson Sampling exploration (Redis)**,
wrapped in an async **FastAPI** + **Redis** + **Prometheus/Grafana** backend, an **8-page React + TypeScript + Tailwind console (`web/`)** (plus optional Streamlit `ui/`),
and verified by the bundled **`interfex`** statistical engine (**CUPED, SRM/SMD, category-cluster ICC/DEFF, 4-world S0–S3 ground-truth validation, cluster-quality refusal sweeps, always-valid mSPRT sequential monitoring, and Bonferroni/Holm/BH multiple testing**), plus **ablation**, **off-policy evaluation (IPS/SNIPS/DR)**, **PSI/KS drift checks**, **ONNX Runtime parity**, and **in-process + live HTTP latency benchmarks**.

[![CI](https://github.com/Raghunath2604/cascade-recsys/actions/workflows/ci.yml/badge.svg)](https://github.com/Raghunath2604/cascade-recsys/actions/workflows/ci.yml)
[![Live Console](https://img.shields.io/badge/Live_Demo-cascade--recsys.vercel.app-0D5C6D?logo=vercel)](https://cascade-recsys.vercel.app)

> **Live Web Console:** [https://cascade-recsys.vercel.app](https://cascade-recsys.vercel.app)
> Runs in **Snapshot · RetailRocket mode** automatically on Vercel (real exported RetailRocket candidate pools, cold items, and all verified reports + exact client-side hierarchical Beta-Bernoulli Thompson Sampling persisted in `localStorage`, zero mock numbers). Set `VITE_API_BASE_URL` to connect the same frontend to a live FastAPI + Qdrant + Redis server.

---

## Architecture

```mermaid
flowchart LR
  subgraph Offline["Offline Pipeline (3 strictly chronological windows)"]
    D["RetailRocket CSVs<br/>(events + item properties)"] --> P["Clean + validate schema<br/>t_min | T1 | T2 | t_max"]
    P --> TT["PyTorch Two-Tower<br/>(SparseAdam, ID dropout,<br/>logQ + hard negatives)"]
    TT --> IDX[("Qdrant HNSW<br/>150,159 x 64-d<br/>(as of T1 / T2)")]
    P --> FS["Point-in-time<br/>FeatureStore"]
    IDX --> RK["LightGBM LambdaRank<br/>(20 features, graded labels)"]
    FS --> RK
  end
  subgraph Online["Online Serving (FastAPI + Redis + Qdrant)"]
    REQ["POST /recommend"] --> C{"Redis cache<br/>(ranked list only)"}
    C -- miss --> UT["User Tower<br/>(recency-pooled history)"] --> ANN["Qdrant top-100<br/>(exclude seen)"] --> FE["pair_features()<br/>(shared w/ training)"] --> LG["LightGBM<br/>top-50"] --> C
    C --> TS["Thompson Bandit<br/>8 exploit + 2 explore<br/>(runs AFTER cache)"]
    TS --> OUT["10-item slate<br/>+ X-Request-ID"]
    FB["POST /feedback"] --> BS[("Redis Bandit Hashes<br/>(HINCRBY / HMGET)")] --> TS
    OUT --> PR["GET /metrics<br/>(Prometheus + Grafana)"]
  end
  subgraph Exp["Experimentation Engine (Interfex)"]
    AB["evaluation/ab_cuped.py<br/>(SRM, SMD, CUPED, Welch)"] --> IX["interfex/<br/>(S0-S3, mSPRT, ICC/DEFF,<br/>Cluster Sweep, BH/Holm)"]
    IX --> UI["8-Page React Console<br/>(/interfex + /api/v1/interfex)"]
  end
```

**Core serving invariant:** only the ranked candidate list is cached; the Thompson Sampling bandit runs **after** the cache so exploration and `/feedback` updates are never frozen.

---

## Production Tech Stack

| Layer | Technology | Role |
|---|---|---|
| Retrieval (Stage 1) | PyTorch Two-Tower (`SparseAdam` + dense `Adam`) | 64-d L2-normalized embeddings; content features + 25% ID dropout for cold items; logQ-corrected sampled softmax + hard negatives |
| Vector Search | Qdrant (`v1.12.1`, HNSW cosine) | Serves top-100 ANN candidates (`150,159` items); exact NumPy fallback if unreachable |
| Baseline Retriever | Truncated SVD (`scikit-learn` / `scipy`) | Same encoder interface; enables dependency-light mode & ablation comparison |
| Ranking (Stage 2) | LightGBM LambdaRank | 20 point-in-time user/item/pair features, single `pair_features()` code path, graded labels (`view=1, cart=2, buy=3`) |
| Exploration (Stage 3) | Non-contextual Beta-Bernoulli Thompson Sampling | Hierarchical prior `global → category → item` on realistic CTR scale (`Beta(1, 99)`); Redis hash backend (`BANDIT_BACKEND=redis`) or atomic JSON in-memory fallback |
| Serving & Cache | FastAPI + Uvicorn + Pydantic v2 + Redis 7 | `POST /recommend`, `POST /feedback`, `GET /health`, `GET /ready`, `GET /metrics`, `/api/v1/*` console routes, CORS, `X-Request-ID`, `asyncio.to_thread` offload |
| Experimentation Engine | Bundled `interfex` (`numpy`/`scipy`/`pandas`) | Drop-in engine behind `evaluation/ab_cuped.py`: SRM, SMD, CUPED, Welch, Hajek cluster-ratio, `ICC`/`DEFF`, `mSPRT` confidence sequences, Pocock/OBF bounds, `BH`/`Holm`/`Bonferroni`, 4-world validation (`S0`–`S3`), cluster-quality refusal sweep |
| ONNX Runtime & Drift | `onnx` / `onnxruntime` + `scipy` PSI/KS | Two-Tower ONNX export verified at `1.79e-7` FP32 parity (`6.15×` faster CPU p50); chronological PSI/KS & embedding collapse diagnostics |
| Observability | Prometheus + Grafana (`--profile monitoring`) | Pre-provisioned dashboard for QPS, p50/p95/p99 latency, cache hit ratio, exploration rate, clicks, and fallback count |
| Web Console & Packaging | **React 18 + TypeScript + Vite + Tailwind + Recharts** (`web/`), Nginx, Streamlit (`ui/`), Docker Compose, GitHub Actions | 8-page interactive ML console (Overview, Playground w/ live 4-policy diff, Exploration Beta PDFs, Experiments forest plots & CUPED calculator, **Interfex** sequential monitor / peeking / 4-world / sweep / design selector, Evaluation & Drift, Models & ONNX, Operations live polling); CI runs `ruff` + `pytest` (`tests/` + `tests_interfex/`) + `tsc` + `vite build` + Docker build |

---

## Verified Status (Honest Engineering Record)

| Component | Verified Here | Notes |
|---|---|---|
| Real RetailRocket prep, schema validation, 3-window splits | **Yes** | `1,702,586` events, `405,967` users, `165,492` items, `138` days (`reports/full_run_retailrocket/data_report.json`) |
| PyTorch Two-Tower training (`SparseAdam`) | **Yes** | 4 epochs in `288.2s` on CPU (`val recall@100: 0.2863 → 0.3590`) |
| LightGBM LambdaRank training | **Yes** | `1,840,300` rows, `18,403` users (`val NDCG@10: 0.1253 → 0.1971`) |
| Real Docker Qdrant (`v1.12.1`) + Redis (`7-alpine`) | **Yes** | `150,159` vectors synced in ~25s; live Redis cache + Redis bandit hashes verified |
| Interfex × Shelfwise Integration | **Yes** | `ab_cuped.py` delegates to `interfex.estimators`/`diagnostics`; `evaluation/interfex_suite.py` generated real `interfex_validation.json` and `interfex_retailrocket.json` (8,000-user arrival-ordered mSPRT, ICC/DEFF audit, BH/Holm/Bonferroni) |
| Vercel Production Console | **Yes** | Deployed to [cascade-recsys.vercel.app](https://cascade-recsys.vercel.app) with `vercel.json` SPA rewrites, immutable asset caching, security headers, and real RetailRocket snapshot JSONs |
| FastAPI + React/TS Console + Streamlit UI + HTTP bench | **Yes** | Initial 7 React pages verified in Chrome (0 JS errors, 0 failed API calls); new `Interfex` tab typechecked, built, and verified in snapshot JSON (live Chrome click-through pending Chrome remote debugging prompt); Streamlit `/_stcore/health` returned `ok` |
| ONNX Runtime export & drift report | **Yes** | User tower `max|diff| = 1.79e-7`, `6.15×` p50 CPU speedup (`0.817 ms → 0.133 ms`); `73.4%` unseen test users, `29.5%` unseen test items, no embedding collapse |
| `ruff` + `pytest` + `tsc` + `vite build` + smoke test | **Yes** | `ruff`: 0 errors; `tsc --noEmit` & `vite build`: clean; **`pytest`: 85/85 passed** (49 Shelfwise + 36 Interfex); `two_tower + qdrant + lightgbm` smoke passed |
| Docker Compose `api` / `ui` / `prometheus` / `grafana` containers | **Config & build verified; host disk-limited** | `docker compose --profile monitoring --profile train config --quiet` passed; `api`/`ui` image finished `pip install` & layer export, but the host `C:` drive hit `1.92 GB` free (`docker_data.vhdx = 122.82 GB`) before final container startup. Verified in CI workflow. |

---

## Results — Real RetailRocket (Full Stack)

Exact JSON and Markdown outputs are checked in under [`reports/full_run_retailrocket/`](reports/full_run_retailrocket/).
(The earlier dependency-light SVD + sklearn run is kept separately in [`reports/sample_run_lite_retailrocket/`](reports/sample_run_lite_retailrocket/).)

Dataset after cleaning: **1,702,586 events · 405,967 visitors · 165,492 items · 138 days**
(dropped 22 bot-like visitors with >1,500 events; `84.6%` items have category, `83.4%` have price; sparsity `99.9983%`).
Chronological event windows: **tower `1,083,826`** / **ranker `327,602`** / **test `291,158`**.

### Two-Tower Training (`reports/full_run_retailrocket/two_tower_training.json`)

| Epoch | Sampled Softmax Loss | Val Recall@100 |
|---:|---:|---:|
| 1 | 5.4811 | 0.2863 |
| 2 | 4.9081 | 0.3167 |
| 3 | 4.6929 | 0.3170 |
| 4 | 4.5353 | **0.3590** |

### Offline Ablation (5,000 test-window users, items new to the user)

| Policy | recall@10 | recall@50 | recall@100 | ndcg@10 | mrr@10 | coverage@10 | diversity@10 | cold_item_share@10 | cold_item_recall@10 | sim_ctr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| popularity | 0.0062 | 0.0168 | 0.0226 | 0.0039 | 0.0037 | 0.0001 | 0.7784 | 0.0000 | 0.0000 | 0.0021 |
| svd_mf (baseline) | 0.0058 | 0.0155 | 0.0229 | 0.0037 | 0.0040 | 0.2503 | 0.7499 | 0.6161 | 0.0039 | 0.0032 |
| two_tower retrieval | 0.0188 | 0.0457 | **0.0625** | 0.0116 | 0.0125 | 0.0951 | 0.2081 | 0.2399 | 0.0024 | 0.0046 |
| **+ LightGBM ranker** | **0.0239** | **0.0504** | **0.0625** | **0.0146** | **0.0152** | 0.0921 | 0.2091 | 0.0756 | 0.0027 | 0.0047 |
| + Thompson bandit | 0.0220 | - | - | 0.0137 | 0.0145 | 0.1103 | 0.2248 | 0.0975 | 0.0027 | **0.0048** |

*Bandit row is measured over first-session top-10 slates only, so Recall@50/100 do not apply.*

**By user segment (NDCG@10):**

| Policy | Cold users (≤3 history, n=4,042) | Warm users (>3 history, n=958) |
|---|---:|---:|
| popularity | 0.0039 | 0.0040 |
| svd_mf (baseline) | 0.0034 | 0.0049 |
| two_tower retrieval | 0.0107 | 0.0154 |
| **+ LightGBM ranker** | **0.0129** | **0.0218** |
| + Thompson bandit | 0.0124 | 0.0192 |

Key takeaways:
- Two-Tower improves **Recall@100 by 2.77×** over popularity (`0.0226 → 0.0625`) and **2.73×** over SVD (`0.0229 → 0.0625`).
- Adding LightGBM LambdaRank lifts **NDCG@10 to 3.74× popularity** (`0.0039 → 0.0146`, **5.45×** for warm users!) and **+26% over Two-Tower alone** (`0.0116 → 0.0146`), and **MRR@10 to 4.11× popularity** (`0.0037 → 0.0152`).
- Thompson Sampling lifts **catalog coverage** (`0.0921 → 0.1103`, +20%) and **cold-item share** (`0.0756 → 0.0975`, +29%) while keeping `sim_ctr` at `0.0048`.

### LightGBM Feature Importance (Top 10, `ranker_training.json`)

| Feature | Splits | Group |
|---|---:|---|
| `i_cat_pop_7d` | 165 | item (category 7d popularity) |
| `i_cnt_all` | 149 | item (cumulative count) |
| `p_ret_score` | 136 | pair (Two-Tower cosine) |
| `i_days_since_last` | 134 | item (recency) |
| `p_ret_rank` | 129 | pair (retrieval rank) |
| `i_log_price` | 121 | item (price) |
| `i_age_days` | 120 | item (age) |
| `p_price_gap` | 106 | pair (`\|item_tier - user_mean_tier\|`) |
| `u_mean_price_tier` | 93 | user (price sensitivity) |
| `i_buy_rate` | 84 | item (smoothed conversion) |

### A/B Simulation with CUPED (`4,013` control / `3,987` treatment, 10 sessions × 10 slots, SRM `p=0.771`)

**Two-stage + bandit vs `popularity`:** pooled CTR `0.0020 → 0.0045`

| Method | Abs. diff | Relative lift [95% CI] | SE | p-value |
|---|---:|---:|---:|---:|
| Naive (Welch) | +0.00256 | +129.4% [+112.2%, +146.5%] | 0.00017 | `1.30e-48` |
| **CUPED** (`pre_ctr`) | +0.00258 | **+130.5% [+113.4%, +147.6%]** | 0.00017 | **`8.19e-50`** |

Variance reduction: `0.8%` (`corr(Y, X) = 0.089`; sparse click outcome noise dominates). A/A FPR (500 splits): naive `0.054`, CUPED `0.050` (target `0.05`). MDE: `0.00048` at `n=3,987/arm`.

**Two-stage + bandit vs `single_stage` (Two-Tower only):** pooled CTR `0.0047 → 0.0045`

| Method | Abs. diff | Relative lift [95% CI] | SE | p-value |
|---|---:|---:|---:|---:|
| Naive (Welch) | -0.00017 | -3.7% [-12.9%, +5.6%] | 0.00022 | `0.437` |
| CUPED (`pre_ctr`) | -0.00016 | -3.5% [-12.7%, +5.8%] | 0.00022 | `0.459` |

**Honest interpretation:** reserving 2 of 10 slots for exploration incurs a short-horizon CTR tax that offsets LightGBM's +0.0001 gain over Two-Tower in a static 10-session replay, even though LightGBM decisively outperforms Two-Tower offline (+26% NDCG@10). On denser synthetic data (`corr = 0.347` in the full-stack smoke test), CUPED cuts variance by `12.1%` (dropping `p` from `0.0492` to `0.00717`), and unit tests verify the theoretical `rho^2` identity at `rho = 0.7` (`-49%`).

### Interfex Interference-Aware & Sequential Evaluation (`reports/full_run_retailrocket/interfex_*.json`)

**4-World Ground-Truth Validation (`R = 300` replicates/cell):**

| Scenario | True Global Δ | Unit DiM (95% Cov) | Cluster / Segment Ratio (95% Cov) | Key Finding |
|---|---:|---:|---:|---|
| S0 network, no spillover | `0.300` | `0.299` (`95.7%`) | `0.303` (`95.0%`) | Naive unit test on clustered data drops coverage to `37.3%` |
| S1 network, spillover (`γ=0.4`) | `0.700` | `0.304` (**`0.0%`**) | `0.571` LP / `0.600` oracle (`90.7%` / `94.0%`) | Unit test misses spillover bias (`-0.396`) completely |
| S2 marketplace, scarce supply | `0.000` | **`+0.193`** (**`0.0%`**) | **`+0.0001`** (`94.3%`) | Unit test fabricates 100% false wins from cannibalisation |
| S3 marketplace, abundant supply | `0.216` | `0.216` (`95.7%`) | `0.215` (`96.0%`) | Both designs unbiased when supply does not bind |

**Cluster-Quality Sweep (`γ=0.4`, `R=150`):** bias tracks `-γ · edge cut` (`10.6% → -0.047` vs `-0.042`, `26.4% → -0.119` vs `-0.106`, `42.7% → -0.168` vs `-0.171`, `54.5% → -0.236` vs `-0.218`). At `p_out = 0.008` and `0.015`, label propagation collapses to `1` cluster and Interfex refuses cluster randomisation (`viable = false`).

**Peeking Study (`10 looks`, `R=4,000`, `n=390/arm`, `δ_plan=0.2`):**

| Stopping Rule | Null FPR (`δ=0`) | Power (`δ=0.2`) | Mean Sample Fraction (`δ=0.2`) |
|---|---:|---:|---:|
| Fixed (look once) | `5.0%` | `79.0%` | `100%` |
| Naive peeking (**invalid**) | **`19.5%`** | `86.1%` | `51%` |
| Pocock (`z = 2.555`) | `4.9%` | `67.4%` | `70%` |
| O'Brien-Fleming (`6.598 … 2.087`) | `4.9%` | **`77.8%`** | `77%` |
| mSPRT (always valid) | **`1.0%`** | `46.8%` | `84%` |

Simultaneous mSPRT confidence sequence coverage across all 10 looks: **`99.0%`** (`99.2%` under `δ=0.2`).

**RetailRocket Live Stream Monitor, Subgroup Multiple Testing & Category-Cluster Audit (`8,000` users, `covariate_smd = -0.032`):**
- **Always-valid sequential monitor (`vs popularity`):** safe early stop at **Look 1 (`n = 1,000`)** (`Δ CTR = +0.00242`, `always_valid_p = 6.73e-4`, `can_stop = true`); by `n = 8,000`, nested CS = `[+0.00212, +0.00311]` (`p = 1.20e-46`).
- **Always-valid sequential monitor (`vs single_stage`):** `always_valid_p = 1.0` across all 8 looks (`can_stop = false`); honest null.
- **Cold vs warm opportunity cost (`m = 6`, BH/Holm/Bonferroni):** `vs single_stage` is neutral on cold users (`n=6,481`, `Δ=-0.000017`, `p_bh=0.944`), but warm users (`n=1,519`) show `Δ=-0.001319` (`p_raw=0.0221`, **`p_bh=0.0331`**, `p_holm=0.0662`, `p_bonf=0.132`) — static exploration slots displace stronger LightGBM personalization on warm visitors.
- **Category-cluster sizing audit (`6,770` users, `352` categories ≥5 users, mean size `19.2`):** outcome CTR `ICC = 0.0183`, **`DEFF = 1.334×`** (effective `n = 5,074`; a 10% relative-lift test needs `9,112` users/arm under category-clustering vs `6,830` under unit randomisation). Cluster A/A on `pre_ctr`: `p = 0.105` (`SRM p = 0.201`).

### Off-Policy Evaluation (`8,000` users, position 0, naive logged mean reward `0.0112`)

| Target policy | True value | IPS | SNIPS | DR | DR 95% CI |
|---|---:|---:|---:|---:|---:|
| `popularity top-1` | 0.0110 | 0.0111 | 0.0111 | 0.0114 | [0.0081, 0.0144] |
| `ranker top-1` | 0.0110 | 0.0161 | 0.0163 | 0.0160 | [0.0061, 0.0280] |

Ground truth falls inside the DR 95% CI for both targets.

### Latency Benchmarks

**Hardware:** Intel Core i7-8665U (4 physical cores / 8 logical, 23.8 GB RAM, no GPU), Windows 11, Python 3.12.10, `2,000` requests.

| Mode & Stack | Phase | p50 ms | p95 ms | p99 ms | QPS |
|---|---|---:|---:|---:|---:|
| In-process (`numpy` + `memory`) | Uncached (retrieve + rank + bandit) | 12.39 | 15.25 | 17.32 | 80 |
| In-process (`numpy` + `memory`) | Cached ranked list + live bandit | **0.95** | **2.31** | **3.48** | **844** |
| HTTP c=16 (`qdrant` + `redis` cache + `redis` bandit) | Uncached (retrieve + rank + bandit) | 374.52 | 973.48 | 1364.71 | 35 |
| HTTP c=16 (`qdrant` + `redis` cache + `redis` bandit) | Cached ranked list + live bandit | 155.30 | 443.45 | 701.84 | 80 |

Mean in-process uncached breakdown: `retrieval_ms=7.93`, `rank_ms=3.37`, `bandit_ms=1.11`.
Why HTTP c=16 is slower than in-process: 16 concurrent threads share a single Uvicorn worker (GIL + LightGBM CPU oversubscription) plus 4 Docker Desktop WSL2 loopback round-trips per request (Redis cache + 3 Redis bandit calls + Qdrant HNSW). During low-contention warm-up, `1,378` of `4,520` total requests finished in `≤20 ms` (`44` in `≤10 ms`). See [`docs/DESIGN.md`](docs/DESIGN.md) for the horizontal scaling path.

### ONNX Runtime & Drift Diagnostics (`reports/full_run_retailrocket/{onnx_export,drift}.json`)

| Check | Measured Result |
|---|---|
| ONNX Runtime FP32 parity (64 real users/items) | User tower `max\|diff\| = 1.79e-7`, Item tower `max\|diff\| = 1.19e-7` (`parity_ok: true`) |
| ONNX Runtime CPU latency (300 iters, 1 user) | PyTorch p50 `0.817 ms` (p95 `1.422 ms`) → ONNX p50 **`0.133 ms`** (p95 **`0.248 ms`**) — **`6.15×` p50 speedup** |
| Temporal novelty (`test` vs training) | `73.4%` unseen visitors (vs `< T2`), `29.5%` items absent from tower training |
| Feature drift (`tower_vs_test` PSI) | `user_events_log`: `0.1145` (moderate), `item_events_log`: `0.0844` (stable), `price_tier`: `0.0107` (stable) |
| Embedding health (`150,159 × 64-d`) | L2 norm `1.0000 ± 0.000000`, random-pair cosine `0.3610 ± 0.1767`, collapse warning: **`False`**, cold items: `69.1%` |

---

## Bugs Caught & Fixed by Real-Data Testing

1. **Non-thread-safe `pd.Index.get_indexer` race under `asyncio.to_thread`** — raised `InvalidIndexError` during the first concurrent HTTP benchmark. Replaced with lock-free `np.searchsorted` over sorted `int64` arrays + an 8-thread regression test (`tests/test_service.py`).
2. **Dense `Adam` bottleneck on 132K-item embeddings on CPU** — switched the item-ID embedding to `sparse=True` with `SparseAdam` + dense `Adam`, cutting Two-Tower step time from `693.8 ms` to `144.8 ms` (**4.8× faster**) with an identical `state_dict`.
3. **Prior scale & memoisation bugs** — replaced `Beta(1,1)` prior with hierarchical `Beta(1, 99)` realistic CTR scale and keyed policy memoisation on `(user, k)`. Both are guarded by unit tests.
4. **Local SQLite Qdrant write stall at 150K items** — kept local mode for smoke/unit tests and added `python -m src.cli sync-qdrant` for fast bulk upload to Docker Qdrant server (`150,159` vectors in ~25s).

---

## Quickstart

```bash
# 1. Put RetailRocket archive.zip (or extracted CSVs) into data/raw/ — see data/raw/README.md
# 2. Install dependencies
pip install -r requirements.txt

# 3. Lite mode (no PyTorch / LightGBM / Docker needed)
make smoke          # synthetic sanity check
make lite           # full RetailRocket lite pipeline

# 4. Full stack locally
make train          # prepare -> two-tower -> features -> indexes -> lightgbm
make eval           # ablation -> A/B (CUPED) -> OPE -> in-process benchmark

# 5. Serve with Docker Qdrant + Redis + API + React/TS Console (+ optional Prometheus & Grafana)
docker compose up -d qdrant redis
QDRANT_URL=http://localhost:6333 make sync-qdrant
docker compose up -d --build
# Optional observability & legacy Streamlit UI:
docker compose --profile monitoring --profile streamlit up -d --build
# Endpoints: React Console :5173 | API :8000/docs | Qdrant :6333 | Prometheus :9090 | Grafana :3000 | Streamlit :8501

# Local frontend development:
make serve   # terminal 1 (:8000)
make web     # terminal 2 (:5173, Vite proxies /api, /recommend, /feedback, etc. to :8000)
```

### Example API Calls

```bash
curl -s http://localhost:8000/ready
curl -s -X POST http://localhost:8000/recommend \
  -H 'content-type: application/json' \
  -H 'X-Request-ID: demo-001' \
  -d '{"user_id": 1234, "k": 10, "explore": true, "use_cache": true}'
curl -s -X POST http://localhost:8000/feedback \
  -H 'content-type: application/json' \
  -d '{"user_id": 1234, "item_id": 5678, "clicked": true}'
curl -s http://localhost:8000/metrics
```

---

## Repository Layout

```text
configs/config.yaml              Single source of truth for hyperparameters & backends
src/
  data_pipeline.py               Download/extract, clean, static item attrs, 3 chronological splits
  features.py                    Point-in-time FeatureStore + lock-free np.searchsorted lookup
  two_tower.py                   PyTorch Two-Tower (content + ID dropout, logQ, hard negatives, SparseAdam)
  baselines.py                   PopularityPolicy & SvdEncoder (shared encoder interface)
  vector_index.py                Qdrant HNSW index + exact NumPy fallback
  ranker.py                      LightGBM LambdaRank (sklearn fallback) & feature importance
  bandit.py                      Hierarchical Thompson Sampling + RedisBanditState (HINCRBY/HMGET)
  cache.py                       Redis cache (ranked list only) + TTL LRU MemoryCache fallback
  service.py                     Framework-free serving orchestration, /ready check, Prometheus Metrics
  console_api.py                 Typed /api/v1/* routes (incl. /api/v1/interfex) backing the React console
  api.py                         Async FastAPI app, Pydantic v2 schemas, CORS, X-Request-ID middleware
  simulator.py                   Held-out-behaviour position-biased click simulator
  pipeline.py / cli.py           Idempotent CLI steps (incl. sync-qdrant, interfex, drift, export-onnx, smoke)
interfex/                        Bundled interference-aware experimentation engine (estimators, sequential, validation, diagnostics)
evaluation/
  offline_metrics.py             Recall@K, NDCG@K, MRR@K, coverage, diversity, novelty, cold segments
  ablation.py                    Popularity -> SVD -> Two-Tower -> +LightGBM -> +Bandit
  ab_cuped.py                    Randomised A/B, SRM, SMD, naive vs CUPED Welch test (backed by interfex)
  interfex_suite.py              4-world validation, cluster sweep, peeking study, RetailRocket mSPRT & ICC/DEFF audit
  ope.py                         IPS / SNIPS / Doubly-Robust with 2-fold cross-fitting
  drift.py                       PSI / KS temporal drift & Two-Tower embedding collapse diagnostics
  export_onnx.py                 ONNX export, FP32 parity verification & CPU latency benchmark
  benchmark.py                   In-process & async HTTP p50/p95/p99 + QPS benchmark
web/                             Production 8-page React 18 + TypeScript + Vite + Tailwind + Recharts console (+ Nginx Dockerfile)
monitoring/                      Prometheus scrape config + auto-provisioned Grafana dashboard
ui/app.py                        Lightweight Streamlit demo (optional --profile streamlit)
tests/                           49 Shelfwise unit/integration/concurrency/leakage/drift/console/bridge tests
tests_interfex/                  36 Interfex statistical, sequential, graph, and validation tests
reports/full_run_retailrocket/   Exact JSON/MD outputs (incl. interfex_validation.json & interfex_retailrocket.json)
docs/DESIGN.md                   Architecture decisions, trade-offs, limitations & 100x scaling plan
```

---

## Development & Verification

```bash
make lint           # ruff check src evaluation tests ui
make test           # pytest -q
make smoke-full     # synthetic full stack (Two-Tower + local Qdrant + LightGBM)
make bench          # async HTTP load test against :8000
```

See [`docs/DESIGN.md`](docs/DESIGN.md) for trade-offs, failure modes, and the 100× scaling roadmap.
Licensed under the [MIT License](LICENSE).
