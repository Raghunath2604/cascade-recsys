### Ablation (5000 evaluation users, test window, items new to the user)

| Policy | recall@10 | recall@50 | recall@100 | ndcg@10 | mrr@10 | coverage@10 | diversity@10 | cold_item_share@10 | cold_item_recall@10 | sim_ctr |
|---|---|---|---|---|---|---|---|---|---|---|
| popularity | 0.0062 | 0.0168 | 0.0226 | 0.0039 | 0.0037 | 0.0001 | 0.7784 | 0.0000 | 0.0000 | 0.0021 |
| svd retrieval | 0.0056 | 0.0153 | 0.0229 | 0.0037 | 0.0040 | 0.2502 | 0.7498 | 0.6155 | 0.0036 | 0.0032 |
| + ranker | 0.0106 | 0.0208 | 0.0229 | 0.0070 | 0.0072 | 0.1495 | 0.4719 | 0.1937 | 0.0024 | 0.0038 |
| + Thompson bandit | 0.0104 | - | - | 0.0068 | 0.0070 | 0.1744 | 0.5387 | 0.2511 | 0.0021 | 0.0039 |

Bandit row: metrics are over the first-session slates (top-10 only), so Recall@50/100 do not apply.

#### By user segment (NDCG@10)

| Policy | ndcg@10[cold_users] | n[cold_users] | ndcg@10[warm_users] | n[warm_users] |
|---|---|---|---|---|
| popularity | 0.0039 | 4042 | 0.0040 | 958 |
| svd retrieval | 0.0034 | 4042 | 0.0049 | 958 |
| + ranker | 0.0064 | 4042 | 0.0094 | 958 |
| + Thompson bandit | 0.0063 | 4042 | 0.0087 | 958 |
