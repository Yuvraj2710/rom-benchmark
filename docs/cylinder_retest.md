# The cylinder results on new test runs

The results for the cylinder flow in version 1.2.0 come from one use of two test splits with 32 runs each ([cylinder_comparison.md](cylinder_comparison.md)). Some statements were formed by looking at those runs, above all the explanation of the worst ones. This page checks the main statements on new runs, as [retest.md](retest.md) does for the Burgers equation.

## Rules

These rules and the claims below were written down before the new runs were generated.

- **New runs.** 64 runs for each range of the Reynolds number, twice as many as before, with start fields from a random stream that no other dataset uses. Each Reynolds number lies a quarter into its interval. The midpoints would be those of the training runs.
- **Same models.** POD-Galerkin, DMD, the five trained networks and the matched solver of version 1.2.0. Nothing is fitted to new data or tuned again.
- **One use.** The new splits are measured once. Every claim is reported, whether it holds or not.
- **Claims.** Each one is computed by [cylinder_retest.py](../python/rom_benchmark/cylinder_retest.py) from a results file, in the same way for the first and the new runs. A typical error is a median over runs, for the FNO averaged over the seeds. Where two methods are ranked, except against the solver, the lead must exceed two standard deviations over the FNO seeds.
- **Times are not checked.** They do not depend on the test runs, and neither does the choice of the matched solver, which used validation data.

## Claims

<!-- begin claims -->
| Claim | First test runs | New test runs |
|---|---|---|
| Inside the training range, the typical velocity errors of POD-Galerkin and the FNO are at most 5 percent of the fluctuations, rounded to whole percent | holds | **does not hold** |
| The matched solver has a lower median and maximum than POD-Galerkin and the FNO, for every error, inside and above the range | holds | holds |
| Inside the range, POD-Galerkin has the lower typical velocity error up to T and the FNO after it | holds | holds |
| Inside the range, POD-Galerkin has the lower typical errors of mean drag and lift | holds | holds |
| Above the range on (T, 2T], the typical velocity errors of both are more than ten times those inside | holds | holds |
| Above the range on (T, 2T], POD-Galerkin is typically worse than the mean flow and the FNO is not | holds | holds |
| Above the range, the FNO has the better shedding frequency and the worse lift | holds | holds |
| Above the range, the typical velocity error of the projection is less than a fifth of that of POD-Galerkin | holds | holds |
| DMD, which has seen the run up to T, has the lowest typical velocity error of the three after it | holds | holds |
| No prediction of the three methods blows up | holds | holds |
| In every seed, the largest lift error of the FNO inside the range is at Re below 70 | holds | holds |
| The error of DMD rises with the change of the Reynolds number at the start: rank correlation above 0.5 inside and above the range | holds | holds |
| Inside the range, the same holds on [0, T] for the FNO and not for POD-Galerkin | holds | holds |
<!-- end claims -->

The last three claims needed this check most. They describe single runs or correlations that were found after the first test.

## Errors

Median and maximum over the runs. For the FNO the median is given as mean and standard deviation over seeds, and the maximum is the worst run of any seed.

<!-- begin errors -->
| Reynolds number | Method | Runs | Velocity, [0, T] | Velocity, (T, 2T] | Strouhal number | Mean drag | Lift amplitude |
|---|---|---|---|---|---|---|---|
| Interpolation | POD-Galerkin | first | 0.021 / 0.057 | 0.051 / 0.17 | 0.0011 / 0.0028 | 0.0025 / 0.013 | 0.019 / 0.078 |
| Interpolation | POD-Galerkin | new | 0.022 / 0.065 | 0.072 / 0.16 | 0.00098 / 0.0028 | 0.0024 / 0.013 | 0.019 / 0.082 |
| Interpolation | FNO | first | 0.03 ± 0.0007 / 0.15 | 0.036 ± 0.001 / 0.22 | 0.0015 ± 0.0004 / 0.016 | 0.028 ± 0.009 / 0.12 | 0.046 ± 0.01 / 1 |
| Interpolation | FNO | new | 0.032 ± 0.001 / 0.19 | 0.032 ± 0.001 / 0.35 | 0.0017 ± 0.0003 / 0.18 | 0.025 ± 0.008 / 0.1 | 0.045 ± 0.01 / 1.1 |
| Interpolation | DMD | first | given | 0.011 / 0.29 | 0.00016 / 0.0062 | 0.0041 / 0.05 | 0.0012 / 0.1 |
| Interpolation | DMD | new | given | 0.0095 / 0.15 | 0.00016 / 0.0069 | 0.0023 / 0.023 | 0.0022 / 0.073 |
| Interpolation | Coarse solver | first | 0.0079 / 0.012 | 0.0089 / 0.017 | 3.4e-05 / 4.5e-05 | 7.9e-05 / 0.00043 | 0.00014 / 0.00019 |
| Interpolation | Coarse solver | new | 0.0078 / 0.013 | 0.0089 / 0.018 | 3.3e-05 / 4.4e-05 | 6.9e-05 / 0.00044 | 0.00014 / 0.0042 |
| Extrapolation | POD-Galerkin | first | 0.13 / 0.25 | 1.2 / 1.9 | 0.033 / 0.066 | 0.096 / 0.14 | 0.028 / 0.043 |
| Extrapolation | POD-Galerkin | new | 0.14 / 0.28 | 1.2 / 1.9 | 0.034 / 0.065 | 0.096 / 0.14 | 0.025 / 0.06 |
| Extrapolation | FNO | first | 0.17 ± 0.01 / 0.51 | 0.56 ± 0.04 / 1.6 | 0.0072 ± 0.003 / 0.027 | 0.064 ± 0.04 / 0.31 | 0.11 ± 0.03 / 0.27 |
| Extrapolation | FNO | new | 0.17 ± 0.01 / 0.53 | 0.59 ± 0.05 / 1.5 | 0.0071 ± 0.002 / 0.027 | 0.062 ± 0.03 / 0.32 | 0.097 ± 0.02 / 0.27 |
| Extrapolation | DMD | first | given | 0.026 / 0.4 | 0.00054 / 0.012 | 0.0086 / 0.043 | 0.0023 / 0.062 |
| Extrapolation | DMD | new | given | 0.023 / 0.29 | 0.00057 / 0.0074 | 0.0061 / 0.048 | 0.002 / 0.047 |
| Extrapolation | Coarse solver | first | 0.014 / 0.021 | 0.026 / 0.035 | 2.4e-05 / 5e-05 | 0.0009 / 0.0016 | 0.00036 / 0.0048 |
| Extrapolation | Coarse solver | new | 0.015 / 0.021 | 0.026 / 0.035 | 2.7e-05 / 5.6e-05 | 0.00091 / 0.0015 | 0.00037 / 0.0043 |
<!-- end errors -->

There are 64 new runs per range and 32 first ones. The maximum over more runs tends to be larger, so only the medians can be compared directly.

## The claim that failed

Inside the training range on (T, 2T], the typical error of POD-Galerkin is about 7 percent on the new runs and not 5. What follows was examined after the result was known.

The table gives each typical velocity error with the range in which it falls when the runs are drawn again at random, with repeats, in 95 percent of 10000 draws. For the FNO all seeds get the same runs.

<!-- begin spread -->
| Reynolds number | Method | Error | First test runs | New test runs |
|---|---|---|---|---|
| Interpolation | POD-Galerkin | Velocity, [0, T] | 0.021 (0.02 to 0.029) | 0.022 (0.019 to 0.029) |
| Interpolation | POD-Galerkin | Velocity, (T, 2T] | 0.051 (0.031 to 0.079) | 0.072 (0.041 to 0.1) |
| Interpolation | FNO | Velocity, [0, T] | 0.03 (0.027 to 0.038) | 0.032 (0.029 to 0.036) |
| Interpolation | FNO | Velocity, (T, 2T] | 0.036 (0.03 to 0.041) | 0.032 (0.03 to 0.038) |
| Interpolation | DMD | Velocity, (T, 2T] | 0.011 (0.0069 to 0.018) | 0.0095 (0.0072 to 0.023) |
| Extrapolation | POD-Galerkin | Velocity, [0, T] | 0.13 (0.09 to 0.18) | 0.14 (0.093 to 0.15) |
| Extrapolation | POD-Galerkin | Velocity, (T, 2T] | 1.2 (0.81 to 1.5) | 1.2 (0.86 to 1.5) |
| Extrapolation | FNO | Velocity, [0, T] | 0.17 (0.13 to 0.22) | 0.17 (0.12 to 0.21) |
| Extrapolation | FNO | Velocity, (T, 2T] | 0.56 (0.34 to 0.85) | 0.59 (0.38 to 0.79) |
| Extrapolation | DMD | Velocity, (T, 2T] | 0.026 (0.018 to 0.032) | 0.023 (0.018 to 0.03) |
<!-- end spread -->

- **The first number was less certain than it looked.** The late errors of POD-Galerkin differ so much from run to run that the median over 32 runs is known only roughly. The ranges of the first and the new runs overlap widely, so the two sets do not contradict each other. Version 1.2.0 gave the median without this range.
- **The comparison with the FNO gets clearer.** After T the FNO had the lower typical error on the first runs, but the two ranges overlap there. On the new runs they do not.
- **The main conclusion does not depend on this claim.** The speedups compare the surrogates with a solver that was chosen on validation runs. On the new runs that solver is again more accurate than both.

## The claims about single runs

Rank correlation over the runs of the velocity error with the Reynolds number and with its change at the start, as on the [comparison page](cylinder_comparison.md#worst-runs). The error is on [0, T], for DMD on (T, 2T].

<!-- begin correlations -->
| Reynolds number | Method | With Re, first runs | With Re, new runs | With the change of Re, first runs | With the change of Re, new runs |
|---|---|---|---|---|---|
| Interpolation | POD-Galerkin | -0.10 | -0.03 | 0.34 | 0.48 |
| Interpolation | FNO | 0.12 | -0.08 | 0.78 | 0.65 |
| Interpolation | DMD | -0.11 | -0.27 | 0.74 | 0.75 |
| Extrapolation | POD-Galerkin | 0.95 | 0.97 | 0.22 | 0.36 |
| Extrapolation | FNO | 0.97 | 0.98 | 0.36 | 0.51 |
| Extrapolation | DMD | 0.25 | 0.42 | 0.94 | 0.91 |
<!-- end correlations -->

- **DMD is confirmed.** Its error follows the change in both ranges, as before.
- **The difference between the FNO and POD-Galerkin is smaller than it first looked.** The last claim holds only just: for POD-Galerkin the correlation inside the range is close to the limit of 0.5. Its error depends on the start less than that of the FNO, but it does depend on it.
- **The largest lift errors of the FNO are again at the lowest Reynolds numbers,** in every seed.
- **One network got the shedding frequency of one run badly wrong.** This is the largest Strouhal error of the FNO inside the range, more than ten times the largest of the first runs. It was not examined further.

## What this does not show

The new runs start in the same way as the old ones, and the training data is the same. The check covers the choice of test runs. It does not cover other kinds of starts, another training set or another solver ([limitations.md](limitations.md#the-cylinder-flow)).
