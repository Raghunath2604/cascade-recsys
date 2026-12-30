### A/B simulation: two-stage + bandit vs **single_stage**

Users: 4013 control / 3987 treatment, 10 sessions x 10 slots. Pooled CTR: 0.0047 -> 0.0045. SRM p=0.771.

| Method | Abs. diff in per-user CTR | Relative lift [95% CI] | SE | p-value |
|---|---|---|---|---|
| Naive (Welch) | -0.00017 | -3.7% [-12.9%, +5.6%] | 0.00022 | 0.437 |
| CUPED | -0.00016 | -3.5% [-12.7%, +5.8%] | 0.00022 | 0.459 |

CUPED covariate `pre_ctr`: corr(Y, X) = 0.026, variance reduction = 0.1%, SE shrinks by 0.0%.  
A/A check (500 random splits): false-positive rate naive 0.060, CUPED 0.060 (target 0.05).  
Power: MDE (abs. CTR) naive 0.00062 vs CUPED 0.00062 at n=3987/arm.
