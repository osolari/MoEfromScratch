# Data for the Chapter 3 step-size plot

The 14 rows in `slope.csv` are scalar calculations from `ch03/01_main-chapter-code/check_math.py` on Python 3.13.5. The figure generator is `tools/plot_ch03.py`. See the [chapter guide](../../ch03/README.md) for commands.

| Column | Definition |
|---|---|
| h | Positive logit perturbation. One row per power of ten from 1e-1 to 1e-14. |
| analytic | Partial derivative of the first output feature of row 0 with respect to its logit 0. |
| central | Recompute selection and the first feature at logit 0 plus and minus h. Divide the difference by 2h. |
| error | Absolute difference of central and analytic. |
| across_tie | Central difference of the first feature of row 2 with respect to its logit 1. The selected sets differ across the two evaluations. No derivative is assumed at the tie. |

Each row is a deterministic mathematical example. There are no training observations, sampled replicates or uncertainty intervals.
