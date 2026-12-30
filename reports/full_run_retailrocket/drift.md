### Feature, Label & Embedding Drift Report

Unseen visitors in test window (vs `< T2`): **73.4%**  
Items in test window absent from tower training: **29.5%**

| Comparison | Feature | PSI | Status | KS Stat | Ref Mean | Cur Mean |
|---|---|---:|---|---:|---:|---:|
| tower_vs_ranker | `user_events_log` | 0.1425 | moderate | 0.1175 | 1.390 | 1.284 |
| tower_vs_ranker | `item_events_log` | 0.0597 | stable | 0.0809 | 1.538 | 1.328 |
| tower_vs_ranker | `price_tier` | 0.0093 | stable | 0.0367 | 5.697 | 5.865 |
| tower_vs_test | `user_events_log` | 0.1145 | moderate | 0.1000 | 1.390 | 1.279 |
| tower_vs_test | `item_events_log` | 0.0844 | stable | 0.1011 | 1.538 | 1.291 |
| tower_vs_test | `price_tier` | 0.0107 | stable | 0.0238 | 5.697 | 5.712 |

#### Two-Tower Embedding Health (`index_T2.npz`)
- Vectors: `150159` × `64-d` | L2 norm mean `1.0000` (std `0.000000`)
- Random-pair cosine mean `0.3610` (std `0.1767`) | Collapse warning: `False`
- Cold items (≤5 events): `103787` (`69.1%`)
