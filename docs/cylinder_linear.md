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
