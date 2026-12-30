### Latency benchmark (inprocess, 2000 requests, 1 CPU)

| Phase | p50 ms | p95 ms | p99 ms | QPS |
|---|---|---|---|---|
| uncached (retrieval + rank) | 3.30 | 4.11 | 4.51 | 293 |
| cached ranked list | 0.20 | 0.43 | 0.55 | 4028 |

Mean uncached breakdown (ms): retrieval_ms=2.39, rank_ms=0.65, bandit_ms=0.32

Index backend: numpy | cache backend: memory
