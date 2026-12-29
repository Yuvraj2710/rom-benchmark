# Coarse solvers for the cylinder flow

How accurate is the solver itself when it is made cheaper? The settings and rules are in [cylinder_metrics.md](cylinder_metrics.md#coarse-solvers).

<!-- begin counts -->
Of 81 configurations, 36 failed on the validation split.
<!-- end counts -->
The table holds those whose validation score is better than that of every configuration with less work. The test columns are velocity errors, median and maximum over the runs. The mean flow has an error of about one.

<!-- begin front -->
| Rings | Angles | Steps per saved time | Score | Interpolation, [0, T] | Interpolation, (T, 2T] | Extrapolation, [0, T] | Extrapolation, (T, 2T] |
|---|---|---|---|---|---|---|---|
| 40 | 32 | 10 | 1.089 | 1.093 / 1.178 | 1.333 / 1.639 | 1.162 / infinite (2 broken) | 1.317 / infinite (2 broken) |
| 40 | 32 | 20 | 1.083 | 1.085 / 1.177 | 1.343 / 1.652 | 1.154 / 1.190 | 1.320 / 1.653 |
| 40 | 48 | 20 | 0.894 | 0.894 / infinite (2 broken) | 1.580 / infinite (2 broken) | infinite / infinite (32 broken) | infinite / infinite (32 broken) |
| 57 | 48 | 20 | 0.782 | 0.755 / 0.921 | 1.607 / 1.781 | 0.919 / 0.994 | 1.416 / 1.427 |
| 80 | 48 | 20 | 0.754 | 0.713 / 0.886 | 1.508 / 1.718 | 0.911 / 0.966 | 1.447 / 1.507 |
| 57 | 64 | 20 | 0.541 | 0.519 / 0.623 | 1.253 / 1.560 | 0.590 / 0.670 | 1.613 / 1.680 |
| 80 | 64 | 20 | 0.466 | 0.436 / 0.580 | 1.547 / 1.709 | 0.603 / 0.659 | 1.427 / 1.533 |
| 113 | 64 | 20 | 0.461 | 0.427 / 0.561 | 1.573 / 1.698 | 0.589 / 0.639 | 1.480 / 1.556 |
| 160 | 64 | 20 | 0.450 | 0.412 / 0.551 | 1.585 / 1.692 | infinite / infinite (16 broken) | infinite / infinite (16 broken) |
| 80 | 96 | 40 | 0.264 | 0.249 / 0.332 | 0.541 / 1.048 | 0.360 / 0.408 | 1.292 / 1.469 |
| 113 | 96 | 40 | 0.230 | 0.218 / 0.296 | 0.743 / 1.247 | 0.320 / 0.364 | 1.428 / 1.561 |
| 80 | 128 | 40 | 0.207 | 0.209 / 0.241 | 0.214 / 0.288 | 0.264 / infinite (14 broken) | 0.348 / infinite (14 broken) |
| 113 | 128 | 40 | 0.126 | 0.121 / 0.149 | 0.143 / 0.209 | infinite / infinite (18 broken) | infinite / infinite (18 broken) |
| 160 | 128 | 40 | 0.093 | 0.086 / 0.123 | 0.166 / 0.327 | infinite / infinite (22 broken) | infinite / infinite (22 broken) |
| 225 | 128 | 80 | 0.082 | 0.076 / 0.109 | 0.164 / 0.344 | 0.125 / 0.156 | 0.496 / 0.628 |
| 160 | 192 | 80 | 0.038 | 0.037 / 0.053 | 0.043 / 0.076 | 0.060 / 0.082 | 0.106 / 0.136 |
| 225 | 192 | 80 | 0.008 | 0.008 / 0.012 | 0.009 / 0.017 | 0.014 / 0.021 | 0.026 / 0.035 |
<!-- end front -->

- **This flow cannot be solved cheaply.** The Burgers equation has a smooth, periodic solution, for which a very coarse spectral grid is almost exact. Here the grid must resolve a thin layer at the wall and a long wake at once. With fewer than 96 angles, the error on (T, 2T] is that of a flow with an unrelated phase.
- **Many settings fail.** Too few rings make the solution blow up at the wall. Steps that are too large for the grid make it blow up as well. More angles need smaller steps.
- **A better score does not mean a better forecast.** The score covers [0, T]. After T, a small error in the shedding frequency adds up. Some grids with a lower score have a worse frequency, and then a larger error on (T, 2T].
- **Outside the training range, solvers can break too.** At higher Reynolds numbers the flow is faster and its layers are thinner. Several settings that never fail between 60 and 140 fail for many runs above 140. The score cannot show this, because it uses no such run.

The reference has an error of its own, up to about 0.1 at Re = 180 and less below ([cylinder_datasets.md](cylinder_datasets.md#result)). The coarse solvers share its method and domain, so part of their agreement with it says nothing about the true flow. Errors well below this limit, as in the last row, only show that two versions of one solver agree.

The numbers are in [results/cylinder_coarse.json](../results/cylinder_coarse.json) and [results/cylinder_coarse_finer.json](../results/cylinder_coarse_finer.json), written by `scripts/study_cylinder_coarse.py`.
