# POD-Galerkin and DMD for the cylinder flow

The methods, the settings to be tried and the tests were written before any configuration was scored on validation data. Errors and scores are those of [cylinder_metrics.md](cylinder_metrics.md). Earlier trials used training runs only.

## POD-Galerkin

- **Snapshots.** All training runs on [0, T]: 64 runs with 126 fields each. Their mean is subtracted. It carries the free stream and the condition at the wall, so every mode vanishes far away and sticks to the wall by itself.
- **Inner product.** The modes are orthonormal in the energy of the velocity up to the radius of 20, the norm in which errors are measured. The vorticity alone would give most weight to the thin layer at the wall.
- **Projection.** The vorticity equation is multiplied by the streamfunction of each mode and integrated over the domain. Integration by parts then moves all derivatives of the vorticity onto the streamfunctions. These vanish at the wall together with their normal derivatives, so the vorticity that the wall produces drops out, as the pressure does in a projection of the velocity equation. No model for it is needed.
- **Reynolds number.** Only the diffusion term depends on it, as 1/Re, so one set of matrices serves all Reynolds numbers.
- **Online.** A system of r ordinary equations with constant, linear and quadratic terms, solved in C++ with the fourth-order Runge-Kutta method and four steps per saved time. On training runs, eight steps changed the errors by less than 0.005.
- **Tuned.** Rank 20, 40, 60, 80 and 120, each with four strengths of an added damping, 0, 0.01, 0.03 and 0.1. The damping of mode i is the strength times (i / r)^2, so that it acts mostly on the last modes. It stands in for the energy that these would pass on to the modes that were cut off.

## DMD

As in the first problem, DMD is fitted to a run on [0, T] and continues it to 2T. This is a different and easier task, because the other methods see only the start.

- **Fit.** Exact DMD of the vorticity, with snapshots compared in the energy of the velocity. The mean flow is not subtracted. It appears as an eigenvalue of one.
- **Tuned.** Rank 5, 9, 13, 17 and 21, odd because of the mean flow and pairs of conjugate modes. Each with four starts of the fitted window: 0, 20, 40 and 60 percent of the known run. A linear model of a periodic flow is exact in principle, but the flow is not periodic while it adapts.
- **Score.** Fitted to [0, T/2] of each validation run and scored on (T/2, T].

## Compared with

- **Projection.** The closest field that the POD basis can represent. No reduced model on this basis can do better.
- **Held field.** The field at T, held fixed. A forecast must beat it.
- **Coarse solvers**, by the rule in [cylinder_metrics.md](cylinder_metrics.md#coarse-solvers).

## Tuning result

Validation scores of POD-Galerkin:

<!-- begin pod tuning -->
| Rank | damping 0 | damping 0.01 | damping 0.03 | damping 0.1 |
|---|---|---|---|---|
| 20 | 0.326 | 0.318 | 0.304 | 0.266 |
| 40 | 0.060 | 0.057 | 0.054 | 0.052 |
| 60 | 0.066 | 0.064 | 0.060 | 0.050 |
| 80 | 0.062 | 0.061 | 0.058 | 0.052 |
| 120 | 0.025 | 0.025 | 0.025 | 0.022 |
<!-- end pod tuning -->

Validation scores of DMD, which come from another task and cannot be compared with those above:

<!-- begin dmd tuning -->
| Rank | start 0 | start 0.2 | start 0.4 | start 0.6 |
|---|---|---|---|---|
| 5 | 0.510 | 0.413 | 0.330 | 0.249 |
| 9 | 0.414 | 0.282 | 0.174 | 0.093 |
| 13 | 0.436 | 0.242 | 0.134 | 0.066 |
| 17 | 0.396 | 0.167 | 0.080 | 0.064 |
| 21 | 0.353 | 0.181 | 0.065 | 0.068 |
<!-- end dmd tuning -->

Rank 120, damping 0.1 and a start at 60 percent are the last values that were tried, so better ones may lie beyond them. The budget was used up.

## Test result

Each test split was used once, after the tuning. The columns are errors, median and maximum over the 32 runs of a split. For the velocity, the mean flow has an error of about one. The field held fixed does not shed, so its other errors are infinite.

<!-- begin errors -->
| Reynolds number | Method | Velocity, [0, T] | Velocity, (T, 2T] | Strouhal number | Mean drag | Lift amplitude |
|---|---|---|---|---|---|---|
| Interpolation | POD-Galerkin | 0.021 / 0.057 | 0.051 / 0.17 | 0.0011 / 0.0028 | 0.0025 / 0.013 | 0.019 / 0.078 |
| Interpolation | Projection (best possible) | 0.0034 / 0.0095 | 0.0025 / 0.0064 | 1.7e-05 / 0.00018 | 0.0025 / 0.008 | 0.011 / 0.036 |
| Interpolation | DMD | given | 0.011 / 0.29 | 0.00016 / 0.0062 | 0.0041 / 0.05 | 0.0012 / 0.1 |
| Interpolation | Field at T held fixed | given | 1.3 / 1.3 | infinite / infinite (32 broken) | infinite / infinite (32 broken) | infinite / infinite (32 broken) |
| Extrapolation | POD-Galerkin | 0.13 / 0.25 | 1.2 / 1.9 | 0.033 / 0.066 | 0.096 / 0.14 | 0.028 / 0.043 |
| Extrapolation | Projection (best possible) | 0.021 / 0.038 | 0.024 / 0.048 | 7.9e-05 / 0.00044 | 0.038 / 0.087 | 0.014 / 0.03 |
| Extrapolation | DMD | given | 0.026 / 0.4 | 0.00054 / 0.012 | 0.0086 / 0.043 | 0.0023 / 0.062 |
| Extrapolation | Field at T held fixed | given | 1.3 / 1.3 | infinite / infinite (32 broken) | infinite / infinite (32 broken) | infinite / infinite (32 broken) |
<!-- end errors -->

- **POD-Galerkin works well inside the training range.** From the start field and the Reynolds number alone, it follows the change of the flow and the shedding after it. On the Burgers equation the coarse solver was cheaper at the same accuracy. Here the flow does have few important patterns: 40 modes hold all but 0.05 percent of the energy of the fluctuations.
- **Above the training range it fails after T.** The typical error on (T, 2T] is worse than that of the mean flow. The basis is not the reason, since the projection on it stays accurate. The reduced model sheds at a wrong frequency, by about 3 percent in the typical run, and after T the phase is lost. The amplitude of the lift stays almost right, but the mean drag is about 10 percent off.
- **DMD continues a run very accurately** in both ranges, but it has seen that run up to T. Its worst runs mostly start far from the shedding that belongs to their Reynolds number ([cylinder_comparison.md](cylinder_comparison.md#worst-runs)).
- **The two are not competitors.** DMD needs half of the solution to give the other half. POD-Galerkin needs training runs and then only a start.
