# Why the worst runs fail

This page looks at the runs with the largest test errors and tests an explanation for each method. It is a diagnosis of the models already chosen. Nothing was fitted, tuned or selected with it.

## The worst runs

Run number, viscosity and relative L2 error averaged over (T, 2T], for the five worst runs. The error of the FNO is the mean over five seeds.

<!-- begin worst -->
| Method | Interpolation | Extrapolation |
|---|---|---|
| POD-Galerkin | 0 (0.021): 5.9e-03, 1 (0.022): 3.2e-03, 2 (0.023): 2.0e-03, 3 (0.024): 1.3e-03, 4 (0.026): 1.3e-03 | 0 (0.010): 3.9e-02, 1 (0.010): 3.7e-02, 4 (0.011): 3.1e-02, 2 (0.010): 2.5e-02, 11 (0.012): 2.5e-02 |
| FNO | 2 (0.023): 5.9e-03, 0 (0.021): 5.4e-03, 1 (0.022): 4.6e-03, 7 (0.029): 3.6e-03, 5 (0.027): 3.4e-03 | 7 (0.011): 9.0e-02, 1 (0.010): 8.0e-02, 0 (0.010): 7.3e-02, 2 (0.010): 7.1e-02, 5 (0.011): 6.3e-02 |
| DMD | 8 (0.031): 2.4e-01, 3 (0.024): 2.2e-01, 4 (0.026): 1.9e-01, 2 (0.023): 1.7e-01, 6 (0.028): 1.6e-01 | 8 (0.011): 6.9e-01, 2 (0.010): 6.6e-01, 3 (0.011): 4.8e-01, 4 (0.011): 4.4e-01, 13 (0.012): 4.3e-01 |
| Coarse solver | 0 (0.021): 1.5e-02, 1 (0.022): 1.0e-02, 4 (0.026): 4.5e-03, 2 (0.023): 3.9e-03, 3 (0.024): 3.7e-03 | 0 (0.010): 7.3e-02, 1 (0.010): 6.7e-02, 4 (0.011): 5.4e-02, 11 (0.012): 5.3e-02, 9 (0.011): 4.7e-02 |
<!-- end worst -->

The two splits use the same initial fields, so the same run number means the same field. Most of the worst runs have a viscosity near the lower end of their split.

![Worst run of each method below the training range of viscosity](figures/worst_cases.png)

Each panel shows the worst run on (T, 2T] at the time of its largest error. For the FNO this is one seed.

![Measured causes](figures/failure_causes.png)

## POD-Galerkin: the basis

<!-- begin linear -->
| Viscosity | POD-Galerkin over projection, [0, T] | POD-Galerkin over projection, (T, 2T] | DMD over projection on seen snapshots | Rank correlation of the two | DMD runs with a ratio above 2 |
|---|---|---|---|---|---|
| Interpolation | 1.03 (1.01 to 1.10) | 1.02 (1.01 to 1.08) | 1.20 (0.97 to 8.60) | 0.99 | 7 of 64 |
| Extrapolation | 1.11 (1.04 to 1.30) | 1.08 (1.02 to 1.25) | 1.14 (1.02 to 9.74) | 0.90 | 5 of 64 |
<!-- end linear -->

The projection of the true field onto the basis is the smallest error any model with this basis can have. POD-Galerkin is close to it in every run, including the worst. The reduced dynamics add little. The basis has too few modes for the steepest fronts, and the oscillations in the figure are the usual sign of a front with its high modes cut off.

## DMD: new states, and a map that stops being valid

The DMD prediction is a combination of the snapshots it has seen. The table above compares its error with that of projecting the later field onto the leading directions of those snapshots, at the same rank. DMD uses a slightly different space, so this is nearly but not exactly a lower bound. For most runs the two are close: the later field contains shapes that did not occur before T, and a prediction of this kind cannot reach them.

A few runs are much worse than this projection, among them the worst run of all. For these the map itself was tested. It was applied to the true field for a single step, and only the error inside the seen span was counted.

<!-- begin map -->
| Viscosity | Median map error, seen times | Median map error, later times | Two worst runs, later times | Runs with a growing mode | Rank correlation of error and largest eigenvalue |
|---|---|---|---|---|---|
| Interpolation | 3.1e-12 | 8.4e-05 | run 8: 8.1e-02, run 3: 1.3e-02 | 1 of 64 | -0.69 |
| Extrapolation | 2.2e-06 | 1.6e-02 | run 8: 1.9e-01, run 2: 3.1e-01 | 11 of 64 | 0.02 |
<!-- end map -->

On the times it was fitted to, the map is accurate. After T it is wrong by orders of magnitude more, and most of all in the two worst runs below the training range. The equation is nonlinear, so a linear map that fits one stretch of time need not hold in the next.

**Rejected: growing modes.** An eigenvalue above one makes a mode grow without bound. Few runs have one, and the error does not increase with the largest eigenvalue.

## FNO: low viscosity and steep fronts

Two things change below the training range: the viscosity given to the network, and the fields, which become steeper. Both matter.

Median error on [0, T] for runs that reach a similar largest slope:

<!-- begin steepness -->
| Largest slope of the run | Interpolation | Extrapolation |
|---|---|---|
| 0 to 4 | 2.0e-04 (35 runs) | 1.6e-03 (1 runs) |
| 4 to 7 | 3.8e-04 (19 runs) | 2.1e-03 (4 runs) |
| 7 to 11 | 5.4e-04 (4 runs) | 3.3e-03 (12 runs) |
| 11 to 15 | 2.0e-03 (6 runs) | 6.2e-03 (14 runs) |
| 15 to 20 | no runs | 1.2e-02 (15 runs) |
| 20 to 40 | no runs | 1.9e-02 (18 runs) |
<!-- end steepness -->

At a similar slope, the error is several times larger below the training range. Within each split it also rises with the slope.

The second test takes true fields from one split and asks for one step with the viscosities of the other. The table gives the median error of that single step.

<!-- begin swap -->
|  | Step with viscosity inside the range | Step with viscosity below the range |
|---|---|---|
| Fields of runs inside the range | 4.7e-06 | 5.1e-05 |
| Fields of runs below the range | 1.3e-02 | 4.9e-04 |
<!-- end swap -->

A viscosity below the range raises the error on familiar fields about tenfold. Steep fields raise it further. The largest error appears for steep fields with a viscosity inside the range. Such a pair does not occur in a solution, because a higher viscosity would have smoothed the front, so the network has seen nothing like it. This case shows how strongly the network depends on familiar combinations. It does not occur in the test runs.

<!-- begin facts -->
The largest slope in the training data is 19.4. Below the training range of viscosity, 19 of 64 runs exceed it, among them 10 of the 10 worst runs. The best factor on the viscosity leaves 83% to 99% of the error in the 10 worst runs of each seed. The error at T is 0.04 to 0.53 times the sum of the one-step errors before it.
<!-- end facts -->

- **Errors add up but are not amplified.** The error at T stays below the sum of the one-step errors in every run and seed.
- **Rejected: a wrong effective viscosity.** The network might solve the equation correctly for a viscosity that is too high. Then a solution with an adjusted viscosity would match its prediction. It does not: most of the error remains.

## Coarse solver: the grid

The error of the coarse solver is close to the part of the true field that its grid cannot hold, about 1.0 to 1.4 times that part in the runs below the training range. The ratio is larger only where the error is so small that the time step dominates. More points remove the error ([coarse_solver.md](coarse_solver.md)).

## What this does not show

- The evidence is correlation and direct tests on 128 runs of one equation. It supports the explanations, but it does not exclude other contributions.
- The FNO part describes this configuration and training. A network trained on steeper fields or lower viscosities could behave differently.
