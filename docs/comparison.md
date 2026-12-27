# All methods on all tasks

This page collects the test results. How each method was tuned is in [tuning.md](tuning.md), and the metrics are defined in [metrics.md](metrics.md).

## What each method needs

<!-- begin needs -->
| Method | Needs in advance | Needs for a prediction | Time per run |
|---|---|---|---|
| POD-Galerkin | 256 runs, equations | initial field, viscosity | 50 to 80 ms |
| FNO | 256 runs | initial field, viscosity | 307 to 404 ms |
| DMD | nothing | the run up to T | 5.5 to 7.6 ms for fit and forecast, plus the run up to T |
| Coarse solver, 96 points, 1 step per saved time | equations | initial field, viscosity | 1.9 to 2.4 ms |
<!-- end needs -->

Times are for [0, 2T] on one thread, as ranges over five machines ([cost.md](cost.md)). For DMD they cover the fit and the forecast only. The programs are written in different languages, so the times are indicative.

The coarse solver is the full solver with the least work whose validation error is no larger than that of POD-Galerkin ([coarse_solver.md](coarse_solver.md)). It is a baseline and not a surrogate.

## Errors

<!-- begin matrix -->
| Task | Method | Relative L2 | Energy | Largest slope | Front position | Error growth |
|---|---|---|---|---|---|---|
| Unseen field and viscosity | POD-Galerkin | **8.4e-05** / 3.9e-03 | **1.5e-07** / 1.7e-05 | 9.0e-04 / 3.2e-02 | 9.7e-04 / 3.9e-03 | 0.58 |
| Unseen field and viscosity | FNO | 2.9e-04 ± 2e-05 / 3.0e-03 | 1.4e-04 ± 2e-05 / 1.2e-03 | **4.2e-04 ± 3e-05** / 1.2e-02 | **2.1e-04 ± 8e-06** / 2.8e-03 | 1 |
| Unseen field and viscosity | Coarse solver | 4.0e-05 / 1.3e-02 | 1.5e-08 / 1.2e-04 | 5.4e-04 / 9.3e-02 | 2.5e-05 / 5.7e-04 | 0.1 |
| Viscosity below the training range | POD-Galerkin | 1.0e-02 / 5.2e-02 | **8.0e-05** / 1.5e-03 | 9.0e-02 / 2.7e-01 | 2.0e-03 / 7.1e-03 | 0.72 |
| Viscosity below the training range | FNO | **8.8e-03 ± 4e-04** / 5.6e-02 | 1.8e-03 ± 3e-04 / 1.2e-02 | **5.5e-02 ± 5e-03** / 2.2e-01 | 1.9e-03 ± 2e-04 / 1.0e-02 | 1.3 |
| Viscosity below the training range | Coarse solver | 2.1e-02 / 7.2e-02 | 3.6e-04 / 4.9e-03 | 1.5e-01 / 3.2e-01 | 4.8e-04 / 1.9e-03 | 0.76 |
| Time beyond training | POD-Galerkin | **4.3e-05** / 5.9e-03 | **2.9e-07** / 1.4e-05 | 5.3e-04 / 5.1e-02 | 1.1e-03 / 3.5e-03 | 0.7 |
| Time beyond training | FNO | 3.5e-04 ± 2e-05 / 6.4e-03 | 2.0e-04 ± 2e-05 / 3.0e-03 | 5.2e-04 ± 9e-05 / 3.2e-02 | **4.7e-04 ± 3e-05** / 8.8e-03 | 1.1 |
| Time beyond training | DMD | 8.8e-04 / 2.4e-01 | 7.2e-05 / 1.4e-01 | 5.1e-03 / 1.3e+01 | 5.8e-03 / 2.4e-01 | 25 |
| Time beyond training | Field at T held fixed | 3.2e-01 / 5.5e-01 | 4.6e-01 / 1.3e+00 | 3.8e-01 / 1.0e+00 | 9.3e-02 / 3.1e-01 | 1.9 |
| Time beyond training | Coarse solver | 1.6e-06 / 1.5e-02 | 1.2e-08 / 1.0e-04 | 2.3e-05 / 1.0e-01 | 1.0e-06 / 3.2e-04 | 0.17 |
| Both | POD-Galerkin | **7.3e-03** / 3.9e-02 | **5.8e-05** / 1.1e-03 | 5.4e-02 / 2.5e-01 | **1.8e-03** / 5.6e-03 | 0.55 |
| Both | FNO | 1.6e-02 ± 1e-03 / 1.2e-01 | 2.4e-03 ± 3e-04 / 2.5e-02 | 4.7e-02 ± 5e-03 / 2.1e-01 | 4.2e-03 ± 5e-04 / 3.8e-02 | 1.1 |
| Both | DMD | 2.6e-01 / 6.9e-01 | 8.1e-02 / 3.9e-01 | 7.7e-01 / 2.7e+01 | 7.4e-02 / 3.1e-01 | 1.8 |
| Both | Field at T held fixed | 4.4e-01 / 6.7e-01 | 4.4e-01 / 9.9e-01 | 4.9e-01 / 1.0e+00 | 9.6e-02 / 3.0e-01 | 1.7 |
| Both | Coarse solver | 1.7e-02 / 7.3e-02 | 2.0e-04 / 2.9e-03 | 1.2e-01 / 3.5e-01 | 3.7e-04 / 3.6e-03 | 0.63 |
<!-- end matrix -->

- Each cell gives the median and the maximum over 64 runs of the error averaged over the time window. For the FNO, the median is given as mean and standard deviation over five seeds, and the maximum is the worst run of any seed.
- The lowest median among the three surrogates is bold if its lead is larger than two standard deviations over the FNO seeds. No bold number means that the best two are too close to separate. The spread covers the seeds only and not the choice of test runs. The metrics depend on each other, so counting bold numbers is not a score.
- **Error growth** is the median relative L2 error at the end of the time window divided by that at its middle. Below one, the error falls. It says how an error develops, not how large it is.
- The first two tasks use [0, T], the last two (T, 2T]. DMD and the held field are missing from the first two because they need the run itself.

![Typical and worst errors](figures/comparison.png)

## What the comparison shows

- **No surrogate is worth using for this problem.** The coarse solver is faster than POD-Galerkin and the FNO by more than an order of magnitude and needs no training data. Its typical error is lower inside the training range of viscosity. Below that range it is less accurate than POD-Galerkin, but with 192 points it has a lower median and a lower maximum than every surrogate for every error in the table, and it is still much faster ([coarse_solver.md](coarse_solver.md)).
- **POD-Galerkin is the most accurate surrogate overall.** It has the lowest typical relative L2 error in three of the four tasks and the lowest energy error in all of them. Its error falls with time, as the solution becomes smoother.
- **The FNO places fronts well where it was trained.** Inside the training range it has the lowest typical error of the front position in both time windows, and of the largest slope on [0, T]. It knows no equations, and its energy error is far larger than that of POD-Galerkin in every task.
- **The FNO has a small lead below the training range on [0, T] and loses it after T.** Its error does not fall there while that of POD-Galerkin does.
- **DMD is for short forecasts.** Its error grows by more than an order of magnitude within the second half of (T, 2T] in the training range. Below it, DMD is only moderately better than holding the field fixed. Its worst runs have slopes many times too steep.
- **Lower viscosity is harder than later time.** Leaving the training range of viscosity raises the typical error of POD-Galerkin and the FNO by more than an order of magnitude. Going from [0, T] to (T, 2T] changes it by about a factor of two at most. The flow decays, so this says little about flows that are driven.
