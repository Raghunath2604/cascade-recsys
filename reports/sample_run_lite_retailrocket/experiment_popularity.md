### A/B simulation: two-stage + bandit vs **popularity**

Users: 4013 control / 3987 treatment, 10 sessions x 10 slots. Pooled CTR: 0.0020 -> 0.0037. SRM p=0.771.

| Method | Abs. diff in per-user CTR | Relative lift [95% CI] | SE | p-value |
|---|---|---|---|---|
| Naive (Welch) | +0.00177 | +89.5% [+74.2%, +104.8%] | 0.00015 | 5.31e-30 |
| CUPED | +0.00179 | +90.6% [+75.4%, +105.9%] | 0.00015 | 5.12e-31 |

CUPED covariate `pre_ctr`: corr(Y, X) = 0.100, variance reduction = 1.0%, SE shrinks by 0.5%.  
A/A check (500 random splits): false-positive rate naive 0.054, CUPED 0.050 (target 0.05).  
Power: MDE (abs. CTR) naive 0.00043 vs CUPED 0.00043 at n=3987/arm.
