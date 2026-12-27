# FNO on the test splits

The network was tuned on the validation split ([fno.md](fno.md)), then trained with five new seeds. The test splits were evaluated once. The tables are generated from [results/training_fno.json](../results/training_fno.json), [results/evaluation_fno.json](../results/evaluation_fno.json) and [results/evaluation_linear.json](../results/evaluation_linear.json).

<!-- begin chosen -->
Width 48, 32 modes, 5 layers, learning rate 0.001, 100 epochs, 753985 parameters. Training took 26 minutes per seed on average, on the GPU of an Apple M3.
<!-- end chosen -->

Cells of the linear methods give the median and the maximum over the runs of a split, as in [linear_results.md](linear_results.md). Cells of the FNO give the mean and standard deviation over seeds of this median, then the largest error of any run and seed. The maximum of the FNO is therefore taken over five times as many predictions.

## Unseen fields and viscosities, on [0, T]

<!-- begin early -->
| Viscosity | Method | Relative L2 | Energy | Largest slope | Front position |
|---|---|---|---|---|---|
| Interpolation | FNO | 2.9e-04 ± 2e-05 / 3.0e-03 | 1.4e-04 ± 2e-05 / 1.2e-03 | 4.2e-04 ± 3e-05 / 1.2e-02 | 2.1e-04 ± 8e-06 / 2.8e-03 |
| Interpolation | POD-Galerkin | 8.4e-05 / 3.9e-03 | 1.5e-07 / 1.7e-05 | 9.0e-04 / 3.2e-02 | 9.7e-04 / 3.9e-03 |
| Interpolation | Projection (best possible) | 8.3e-05 / 3.8e-03 | 7.7e-09 / 2.1e-05 | 9.2e-04 / 3.6e-02 | 1.1e-03 / 4.5e-03 |
| Extrapolation | FNO | 8.8e-03 ± 4e-04 / 5.6e-02 | 1.8e-03 ± 3e-04 / 1.2e-02 | 5.5e-02 ± 5e-03 / 2.2e-01 | 1.9e-03 ± 2e-04 / 1.0e-02 |
| Extrapolation | POD-Galerkin | 1.0e-02 / 5.2e-02 | 8.0e-05 / 1.5e-03 | 9.0e-02 / 2.7e-01 | 2.0e-03 / 7.1e-03 |
| Extrapolation | Projection (best possible) | 9.4e-03 / 4.3e-02 | 1.3e-04 / 2.3e-03 | 1.1e-01 / 3.2e-01 | 2.4e-03 / 9.4e-03 |
<!-- end early -->

## Extrapolation in time, on (T, 2T]

<!-- begin late -->
| Viscosity | Method | Relative L2 | Energy | Largest slope | Front position |
|---|---|---|---|---|---|
| Interpolation | FNO | 3.5e-04 ± 2e-05 / 6.4e-03 | 2.0e-04 ± 2e-05 / 3.0e-03 | 5.2e-04 ± 9e-05 / 3.2e-02 | 4.7e-04 ± 3e-05 / 8.8e-03 |
| Interpolation | POD-Galerkin | 4.3e-05 / 5.9e-03 | 2.9e-07 / 1.4e-05 | 5.3e-04 / 5.1e-02 | 1.1e-03 / 3.5e-03 |
| Interpolation | Projection (best possible) | 4.2e-05 / 5.6e-03 | 1.9e-09 / 3.4e-05 | 5.8e-04 / 5.7e-02 | 1.1e-03 / 3.6e-03 |
| Interpolation | DMD | 8.8e-04 / 2.4e-01 | 7.2e-05 / 1.4e-01 | 5.1e-03 / 1.3e+01 | 5.8e-03 / 2.4e-01 |
| Interpolation | Field at T held fixed | 3.2e-01 / 5.5e-01 | 4.6e-01 / 1.3e+00 | 3.8e-01 / 1.0e+00 | 9.3e-02 / 3.1e-01 |
| Extrapolation | FNO | 1.6e-02 ± 1e-03 / 1.2e-01 | 2.4e-03 ± 3e-04 / 2.5e-02 | 4.7e-02 ± 5e-03 / 2.1e-01 | 4.2e-03 ± 5e-04 / 3.8e-02 |
| Extrapolation | POD-Galerkin | 7.3e-03 / 3.9e-02 | 5.8e-05 / 1.1e-03 | 5.4e-02 / 2.5e-01 | 1.8e-03 / 5.6e-03 |
| Extrapolation | Projection (best possible) | 6.6e-03 / 3.2e-02 | 4.5e-05 / 1.1e-03 | 6.9e-02 / 3.0e-01 | 2.2e-03 / 7.2e-03 |
| Extrapolation | DMD | 2.6e-01 / 6.9e-01 | 8.1e-02 / 3.9e-01 | 7.7e-01 / 2.7e+01 | 7.4e-02 / 3.1e-01 |
| Extrapolation | Field at T held fixed | 4.4e-01 / 6.7e-01 | 4.4e-01 / 9.9e-01 | 4.9e-01 / 1.0e+00 | 9.6e-02 / 3.0e-01 |
<!-- end late -->

![Error against time](figures/fno_error_against_time.png)

## Every seed

Relative L2 error, median and maximum over the runs.

<!-- begin seeds -->
| Seed | Training time (s) | Load average before / after | Interpolation, [0, T] | Interpolation, (T, 2T] | Extrapolation, [0, T] | Extrapolation, (T, 2T] |
|---|---|---|---|---|---|---|
| 2027 | 1581 | 70 / 128 | 2.9e-04 / 3.0e-03 | 3.7e-04 / 5.5e-03 | 8.7e-03 / 4.5e-02 | 1.5e-02 / 8.8e-02 |
| 2028 | 1597 | 128 / 53 | 3.2e-04 / 2.7e-03 | 3.7e-04 / 5.9e-03 | 9.0e-03 / 5.6e-02 | 1.6e-02 / 1.1e-01 |
| 2029 | 1509 | 53 / 96 | 2.8e-04 / 2.8e-03 | 3.6e-04 / 6.4e-03 | 9.1e-03 / 3.7e-02 | 1.8e-02 / 8.9e-02 |
| 2030 | 1593 | 96 / 126 | 3.1e-04 / 2.7e-03 | 3.2e-04 / 5.7e-03 | 8.9e-03 / 5.3e-02 | 1.6e-02 / 1.2e-01 |
| 2031 | 1500 | 126 / 113 | 2.7e-04 / 2.5e-03 | 3.6e-04 / 5.9e-03 | 8.1e-03 / 5.0e-02 | 1.5e-02 / 9.2e-02 |
<!-- end seeds -->

The training times were measured while other programs used the machine, as the load averages on 8 cores show. They are not a clean cost measurement. The time of a prediction is in [cost.md](cost.md).

## What the results show

- **Inside the training range POD-Galerkin has the lower typical error.** The median error of the FNO is several times larger in both time windows. The worst runs of the two methods are about equally bad.
- **The FNO is better at fronts and worse at energy in that range.** On [0, T] its typical errors of the largest slope and the front position are smaller than those of POD-Galerkin, whose basis cannot resolve the steepest fronts. Its energy error is much larger. The POD-Galerkin convection term conserves energy by construction, while the FNO has to learn the energy balance from data.
- **Below the training range the two are close on [0, T].** The median error of every seed is slightly below that of POD-Galerkin, and even below the projection error, which is a limit only for methods that use this POD basis. The gap is small, and the POD-Galerkin rank was capped for reasons of cost. This does not show that the FNO extrapolates better in viscosity.
- **After T the FNO falls behind at low viscosity.** Its error keeps growing slowly while the error of POD-Galerkin falls, and its worst run is about three times worse. Both methods lose more than an order of magnitude of accuracy compared with the training range.
- **The rollout is stable.** No run of any seed broke in 200 steps, twice the length seen in training. The flow decays, which helps ([datasets.md](datasets.md)). A forced flow could behave differently.
- **The seed matters little here.** The spread over seeds is much smaller than the differences between methods, except on [0, T] below the training range, where the methods are close. Five seeds give only a rough estimate of this spread, and it says nothing about other configurations.
- **The FNO beats DMD where DMD fails.** Just after T, DMD is more accurate because it was fitted to the run itself. Its error then grows quickly and passes that of the FNO before 2T in both splits.

## Limits

- Working on 512 points adds an error of at most a few millionths, far below the errors above. It is recorded in the results file as `grid`.
- The weights are not in the repository. The results file holds their checksums. Training again on a GPU gives similar but not identical weights.
