### Latency benchmark (http, 2000 requests, 8 CPU)

| Phase | p50 ms | p95 ms | p99 ms | QPS |
|---|---|---|---|---|
| uncached (retrieval + rank) | 395.88 | 858.31 | 1291.71 | 36 |
| cached ranked list | 143.59 | 371.17 | 520.56 | 91 |

Index backend: qdrant | cache backend: redis | bandit backend: redis | stack: two_tower + lightgbm
