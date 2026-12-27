# Coarse solver as a baseline

The reference solver keeps its error below 1e-6 ([datasets.md](datasets.md)). No surrogate here is that accurate, so a speedup over the reference solver compares a cheap inaccurate method with an expensive accurate one. The fair question is whether a surrogate is faster than the same solver on a grid that gives the same error.

## How it is measured

- **Configurations.** Nine grids from 64 to 1024 points, each with 1, 2, 4 and 10 time steps per saved time, 36 in total. A run that diverges counts as broken.
- **Same task.** Each run starts from the same initial field and gives all saved times on the stored grid of 1024 points. The interpolation to that grid is part of the timed work, as the expansion to the grid is for POD-Galerkin.
- **Matching.** For each surrogate, the baseline is the configuration with the least work whose validation score is at most the score of the surrogate. Work is steps times N log2(N), so the choice does not depend on a clock. The score is the one used for tuning ([tuning.md](tuning.md)). No test data is used. This rule was written before any configuration was run.
- **Not a tuned method.** The 36 configurations exceed the tuning budget of 20. The budget limits the search for a good surrogate, while this is a scan of the only two settings the solver has.
- **DMD is not matched.** Its score comes from a different task, a forecast of a run it has partly seen.

## Result

<!-- begin match -->
| Surrogate | Its score | Matched coarse solver | Its score | Surrogate (ms) | Coarse solver (ms) | Coarse solver faster by |
|---|---|---|---|---|---|---|
| POD-Galerkin | 7.6e-05 | 96 points, 1 step per saved time | 2.4e-05 | 50 to 80 | 1.9 to 2.4 | 23 to 35 times |
| FNO | 3.0e-04 | 96 points, 1 step per saved time | 2.4e-05 | 307 to 404 | 1.9 to 2.4 | 159 to 165 times |
<!-- end match -->

Times are for one run over [0, 2T] on one thread, as ranges over the five machines of [cost.md](cost.md).

Relative L2 error on the test splits, median and maximum over the runs. For the FNO the median is given as mean and standard deviation over seeds.

<!-- begin errors -->
| Method | Interpolation, [0, T] | Interpolation, (T, 2T] | Extrapolation, [0, T] | Extrapolation, (T, 2T] |
|---|---|---|---|---|
| POD-Galerkin | 8.4e-05 / 3.9e-03 | 4.3e-05 / 5.9e-03 | 1.0e-02 / 5.2e-02 | 7.3e-03 / 3.9e-02 |
| FNO | 2.9e-04 ± 2e-05 / 3.0e-03 | 3.5e-04 ± 2e-05 / 6.4e-03 | 8.8e-03 ± 4e-04 / 5.6e-02 | 1.6e-02 ± 1e-03 / 1.2e-01 |
| 96 points, 1 step per saved time | 4.0e-05 / 1.3e-02 | 1.6e-06 / 1.5e-02 | 2.1e-02 / 7.2e-02 | 1.7e-02 / 7.3e-02 |
| 192 points, 1 step per saved time | 1.8e-07 / 5.0e-04 | 2.0e-08 / 5.3e-04 | 1.3e-03 / 1.2e-02 | 7.5e-04 / 1.1e-02 |
<!-- end errors -->

<!-- begin strict -->
The least work that gives lower median and maximum errors than POD-Galerkin in all four columns is 192 points, 1 step per saved time. It is 16 to 24 times faster than POD-Galerkin.
<!-- end strict -->
This second configuration was found by looking at the test errors. It describes the results and is not a selection that could be made in advance.

![Error against time per run](figures/coarse_error_against_time.png)

## What this shows

- **The speedup of POD-Galerkin disappears.** It exists only against a solver that is far more accurate than needed. A solver with the same typical validation error is much faster than POD-Galerkin, needs no training data and has no offline cost to recover.
- **The matched solver is not better everywhere.** It was matched on the typical run in the training range. Its worst runs there are less accurate than those of POD-Galerkin, and so is its typical run below the training range, where the fronts need more modes than the grid holds. A grid twice as fine removes this and is still much faster.
- **The FNO has no accuracy advantage either.** The matched solver has a lower typical error inside the training range. Below it the FNO is more accurate than the matched solver on [0, T]. After T their typical errors are about equal and the worst run of the FNO is worse. The finer solver is more accurate than the FNO in every column. It is also much slower on one thread.
- **The reason is the problem, not a mistake in the methods.** One-dimensional Burgers with periodic boundaries and a smooth solution is the ideal case for a spectral solver, whose error falls very fast with the number of modes. A reduced model with r modes needs about r^3 / 2 multiplications per evaluation, a spectral solver about N log N. With no compact low-dimensional structure in the data ([pod.md](pod.md)), the reduced model has nothing to gain from fewer modes.
- **This does not carry over to other problems.** In two or three dimensions, with walls, or where one step of the full solver is expensive, the balance can be different. The benchmark cannot show that.

## Limits

- **The reference shares the method of the baseline.** The reference data has its own error of up to about 1e-6. Smaller errors measured here only show that two versions of the same solver agree.
- **POD-Galerkin uses two time steps per saved time.** Its largest useful step was not searched. One step instead of two could halve its time at most, which does not change the conclusion.
- **The solver was run as it is.** Neither solver was tuned for speed beyond compiler optimization.
