# The models of version 1.0.0 on new test runs

The first test splits have been used up: their errors led to the ideas for better models. New splits were made for that work, with new initial fields, new viscosities and twice as many runs ([datasets.md](datasets.md)). Before any model is changed, those of version 1.0.0 were measured on them once, without fitting or tuning anything again. This serves two purposes: it is the reference for improved models, and it shows whether the published statements were luck of the first test runs.

The claims and the rules ([tuning.md](tuning.md#models-improved-after-the-first-test)) were fixed before the new runs were generated.

## Claims

<!-- begin claims -->
| Claim | First test runs | New test runs |
|---|---|---|
| Inside the training range, the solver with 96 points has a lower typical error than POD-Galerkin and the FNO | holds | holds |
| The solver with 192 points has a lower median and maximum than every surrogate, for every error and task | holds | holds |
| POD-Galerkin has the lowest typical error of the surrogates in all tasks but one | holds | holds |
| Below the training range on [0, T], the FNO has the lowest typical error of the surrogates | holds | holds |
| Inside the training range, the FNO has the lowest typical error of the front position | holds | holds |
| Below the training range, the typical errors of POD-Galerkin and the FNO are more than ten times larger | holds | holds |
| The typical error of POD-Galerkin is at most 1.3 times that of the projection | holds | holds |
<!-- end claims -->

A typical error is a median over runs. "Lowest" means lowest by more than two standard deviations over the FNO seeds, as in [comparison.md](comparison.md).

The second claim needed this check most. The solver with 192 points was found by looking at the errors on the first test splits, so its lead there could have been a result of the search. On the new runs nothing was searched.

## Errors

Relative L2 error, median and maximum over the runs. For the FNO the median is given as mean and standard deviation over seeds, and the maximum is the worst run of any seed.

<!-- begin errors -->
| Task | Method | First test runs | New test runs |
|---|---|---|---|
| Unseen field and viscosity | POD-Galerkin | 8.4e-05 / 3.9e-03 | 7.6e-05 / 8.1e-03 |
| Unseen field and viscosity | FNO | 2.9e-04 ± 2e-05 / 3.0e-03 | 2.8e-04 ± 1e-05 / 5.2e-03 |
| Unseen field and viscosity | 96 points, 1 step per saved time | 4.0e-05 / 1.3e-02 | 1.8e-05 / 1.8e-02 |
| Unseen field and viscosity | 192 points, 1 step per saved time | 1.8e-07 / 5.0e-04 | 1.5e-07 / 9.4e-04 |
| Viscosity below the training range | POD-Galerkin | 1.0e-02 / 5.2e-02 | 9.9e-03 / 5.0e-02 |
| Viscosity below the training range | FNO | 8.8e-03 ± 4e-04 / 5.6e-02 | 7.6e-03 ± 9e-04 / 6.3e-02 |
| Viscosity below the training range | 96 points, 1 step per saved time | 2.1e-02 / 7.2e-02 | 1.9e-02 / 7.8e-02 |
| Viscosity below the training range | 192 points, 1 step per saved time | 1.3e-03 / 1.2e-02 | 1.1e-03 / 1.3e-02 |
| Time beyond training | POD-Galerkin | 4.3e-05 / 5.9e-03 | 3.9e-05 / 7.3e-03 |
| Time beyond training | FNO | 3.5e-04 ± 2e-05 / 6.4e-03 | 3.5e-04 ± 3e-05 / 8.9e-03 |
| Time beyond training | DMD | 8.8e-04 / 2.4e-01 | 1.1e-03 / 2.7e-01 |
| Time beyond training | 96 points, 1 step per saved time | 1.6e-06 / 1.5e-02 | 1.3e-06 / 1.4e-02 |
| Time beyond training | 192 points, 1 step per saved time | 2.0e-08 / 5.3e-04 | 2.1e-08 / 4.6e-04 |
| Both | POD-Galerkin | 7.3e-03 / 3.9e-02 | 6.6e-03 / 4.9e-02 |
| Both | FNO | 1.6e-02 ± 1e-03 / 1.2e-01 | 1.5e-02 ± 2e-03 / 1.1e-01 |
| Both | DMD | 2.6e-01 / 6.9e-01 | 2.5e-01 / 1.4e+00 |
| Both | 96 points, 1 step per saved time | 1.7e-02 / 7.3e-02 | 1.4e-02 / 7.5e-02 |
| Both | 192 points, 1 step per saved time | 7.5e-04 / 1.1e-02 | 5.6e-04 / 1.2e-02 |
<!-- end errors -->

The new splits have 128 runs and the first ones 64. The maximum over more runs tends to be larger, so only the medians can be compared directly.

## What this does not show

The new fields come from the same random family as the old ones, and the training data is the same. The check covers the choice of test runs. It does not cover other kinds of fields or another training set ([limitations.md](limitations.md)).
