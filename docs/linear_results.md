# POD-Galerkin and DMD on the test splits

Both methods were tuned on the validation split within the budget of [tuning.md](tuning.md), and the test splits were then evaluated once. The tables are generated from [results/evaluation_linear.json](../results/evaluation_linear.json).

Chosen configurations:

<!-- begin chosen -->
POD-Galerkin: rank 81, damping 0. DMD: rank 26.
<!-- end chosen -->

Each cell gives the median and the maximum over the runs of a split. Errors are averaged over the time window and defined in [metrics.md](metrics.md). "Interpolation" and "extrapolation" refer to viscosity. The initial fields are unseen in both.

## Unseen fields and viscosities, on [0, T]

<!-- begin early -->
| Viscosity | Method | Relative L2 | Energy | Largest slope | Front position |
|---|---|---|---|---|---|
| Interpolation | POD-Galerkin | 8.4e-05 / 3.9e-03 | 1.5e-07 / 1.7e-05 | 9.0e-04 / 3.2e-02 | 9.7e-04 / 3.9e-03 |
| Interpolation | Projection (best possible) | 8.3e-05 / 3.8e-03 | 7.7e-09 / 2.1e-05 | 9.2e-04 / 3.6e-02 | 1.1e-03 / 4.5e-03 |
| Extrapolation | POD-Galerkin | 1.0e-02 / 5.2e-02 | 8.0e-05 / 1.5e-03 | 9.0e-02 / 2.7e-01 | 2.0e-03 / 7.1e-03 |
| Extrapolation | Projection (best possible) | 9.4e-03 / 4.3e-02 | 1.3e-04 / 2.3e-03 | 1.1e-01 / 3.2e-01 | 2.4e-03 / 9.4e-03 |
<!-- end early -->

DMD is missing here because it cannot predict a run from its initial field ([dmd.md](dmd.md)).

## Extrapolation in time, on (T, 2T]

<!-- begin late -->
| Viscosity | Method | Relative L2 | Energy | Largest slope | Front position |
|---|---|---|---|---|---|
| Interpolation | POD-Galerkin | 4.3e-05 / 5.9e-03 | 2.9e-07 / 1.4e-05 | 5.3e-04 / 5.1e-02 | 1.1e-03 / 3.5e-03 |
| Interpolation | Projection (best possible) | 4.2e-05 / 5.6e-03 | 1.9e-09 / 3.4e-05 | 5.8e-04 / 5.7e-02 | 1.1e-03 / 3.6e-03 |
| Interpolation | DMD | 8.8e-04 / 2.4e-01 | 7.2e-05 / 1.4e-01 | 5.1e-03 / 1.3e+01 | 5.8e-03 / 2.4e-01 |
| Interpolation | Field at T held fixed | 3.2e-01 / 5.5e-01 | 4.6e-01 / 1.3e+00 | 3.8e-01 / 1.0e+00 | 9.3e-02 / 3.1e-01 |
| Extrapolation | POD-Galerkin | 7.3e-03 / 3.9e-02 | 5.8e-05 / 1.1e-03 | 5.4e-02 / 2.5e-01 | 1.8e-03 / 5.6e-03 |
| Extrapolation | Projection (best possible) | 6.6e-03 / 3.2e-02 | 4.5e-05 / 1.1e-03 | 6.9e-02 / 3.0e-01 | 2.2e-03 / 7.2e-03 |
| Extrapolation | DMD | 2.6e-01 / 6.9e-01 | 8.1e-02 / 3.9e-01 | 7.7e-01 / 2.7e+01 | 7.4e-02 / 3.1e-01 |
| Extrapolation | Field at T held fixed | 4.4e-01 / 6.7e-01 | 4.4e-01 / 9.9e-01 | 4.9e-01 / 1.0e+00 | 9.6e-02 / 3.0e-01 |
<!-- end late -->

POD-Galerkin starts from the initial field and never sees the run. DMD is fitted to the run up to T. The last row of each group is a baseline without any model.

![Error against time](figures/linear_error_against_time.png)

![Error against rank](figures/linear_error_against_rank.png)

## What the results show

- **POD-Galerkin stays close to the projection error in every test.** The dynamics lose little at the chosen rank. What limits the method is the basis. At viscosities below the training range the fronts are too steep for it, and the error rises by about two orders of magnitude.
- **DMD works for the typical run in the training range and fails at low viscosity.** A linear model can continue a smooth decaying field. It cannot continue fronts that move and merge. At low viscosity its median error is only moderately better than holding the field at time T fixed.
- **DMD is the better choice for short forecasts.** Just after T its median error is lower than that of POD-Galerkin in both splits, because it was fitted to the run itself. This advantage is lost well before 2T.
- **The median hides the failures of DMD.** Its worst run in the interpolation split has an error hundreds of times the median.
- **The choice of the DMD rank is fragile.** Slightly above the chosen rank, single runs grow without bound, because the extra modes are fitted to rounding errors.
- **The chosen POD-Galerkin rank is the highest allowed.** Its error would keep falling at higher rank. The limit is a matter of cost, so this error must be read together with the cost table.
- **Time extrapolation is mild for POD-Galerkin.** Its error does not grow after T, because the flow decays and becomes smoother ([datasets.md](datasets.md)).
