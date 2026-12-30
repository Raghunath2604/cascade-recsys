### Latency benchmark (http, 2000 requests, 8 CPU)

| Phase | p50 ms | p95 ms | p99 ms | QPS |
|---|---|---|---|---|
| uncached (retrieval + rank) | 374.52 | 973.48 | 1364.71 | 35 |
| cached ranked list | 155.30 | 443.45 | 701.84 | 80 |

Index backend: qdrant | cache backend: redis | bandit backend: redis | stack: two_tower + lightgbm
