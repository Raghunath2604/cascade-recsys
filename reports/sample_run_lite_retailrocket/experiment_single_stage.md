### A/B simulation: two-stage + bandit vs **single_stage**

Users: 4013 control / 3987 treatment, 10 sessions x 10 slots. Pooled CTR: 0.0031 -> 0.0037. SRM p=0.771.

| Method | Abs. diff in per-user CTR | Relative lift [95% CI] | SE | p-value |
|---|---|---|---|---|
| Naive (Welch) | +0.00061 | +19.5% [+8.7%, +30.4%] | 0.00017 | 0.000414 |
| CUPED | +0.00062 | +19.8% [+8.9%, +30.6%] | 0.00017 | 0.00035 |

CUPED covariate `pre_ctr`: corr(Y, X) = 0.030, variance reduction = 0.1%, SE shrinks by 0.0%.  
A/A check (500 random splits): false-positive rate naive 0.052, CUPED 0.052 (target 0.05).  
Power: MDE (abs. CTR) naive 0.00049 vs CUPED 0.00049 at n=3987/arm.
