### Latency benchmark (inprocess, 2000 requests, 8 CPU)

| Phase | p50 ms | p95 ms | p99 ms | QPS |
|---|---|---|---|---|
| uncached (retrieval + rank) | 12.39 | 15.25 | 17.32 | 80 |
| cached ranked list | 0.95 | 2.31 | 3.48 | 844 |

Mean uncached breakdown (ms): retrieval_ms=7.93, rank_ms=3.37, bandit_ms=1.11

Index backend: numpy | cache backend: memory
