### Ablation (5000 evaluation users, test window, items new to the user)

| Policy | recall@10 | recall@50 | recall@100 | ndcg@10 | mrr@10 | coverage@10 | diversity@10 | cold_item_share@10 | cold_item_recall@10 | sim_ctr |
|---|---|---|---|---|---|---|---|---|---|---|
| popularity | 0.0062 | 0.0168 | 0.0226 | 0.0039 | 0.0037 | 0.0001 | 0.7784 | 0.0000 | 0.0000 | 0.0021 |
| svd_mf (baseline) | 0.0058 | 0.0155 | 0.0229 | 0.0037 | 0.0040 | 0.2503 | 0.7499 | 0.6161 | 0.0039 | 0.0032 |
| two_tower retrieval | 0.0188 | 0.0457 | 0.0625 | 0.0116 | 0.0125 | 0.0951 | 0.2081 | 0.2399 | 0.0024 | 0.0046 |
| + LightGBM ranker | 0.0239 | 0.0504 | 0.0625 | 0.0146 | 0.0152 | 0.0921 | 0.2091 | 0.0756 | 0.0027 | 0.0047 |
| + Thompson bandit | 0.0220 | - | - | 0.0137 | 0.0145 | 0.1103 | 0.2248 | 0.0975 | 0.0027 | 0.0048 |

Bandit row: metrics are over the first-session slates (top-10 only), so Recall@50/100 do not apply.

#### By user segment (NDCG@10)

| Policy | ndcg@10[cold_users] | n[cold_users] | ndcg@10[warm_users] | n[warm_users] |
|---|---|---|---|---|
| popularity | 0.0039 | 4042 | 0.0040 | 958 |
| svd_mf (baseline) | 0.0034 | 4042 | 0.0049 | 958 |
| two_tower retrieval | 0.0107 | 4042 | 0.0154 | 958 |
| + LightGBM ranker | 0.0129 | 4042 | 0.0218 | 958 |
| + Thompson bandit | 0.0124 | 4042 | 0.0192 | 958 |
