### A/B simulation: two-stage + bandit vs **popularity**

Users: 4013 control / 3987 treatment, 10 sessions x 10 slots. Pooled CTR: 0.0020 -> 0.0045. SRM p=0.771.

| Method | Abs. diff in per-user CTR | Relative lift [95% CI] | SE | p-value |
|---|---|---|---|---|
| Naive (Welch) | +0.00256 | +129.4% [+112.2%, +146.5%] | 0.00017 | 1.3e-48 |
| CUPED | +0.00258 | +130.5% [+113.4%, +147.6%] | 0.00017 | 8.19e-50 |

CUPED covariate `pre_ctr`: corr(Y, X) = 0.089, variance reduction = 0.8%, SE shrinks by 0.4%.  
A/A check (500 random splits): false-positive rate naive 0.054, CUPED 0.050 (target 0.05).  
Power: MDE (abs. CTR) naive 0.00048 vs CUPED 0.00048 at n=3987/arm.
