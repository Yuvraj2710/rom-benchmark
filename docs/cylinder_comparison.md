# All methods on the cylinder flow

This page compares the methods on the flow past a cylinder and sets the outcome next to that for the [Burgers equation](comparison.md). How each was built and tuned is in [cylinder_linear.md](cylinder_linear.md) and [cylinder_fno.md](cylinder_fno.md). The errors are defined in [cylinder_metrics.md](cylinder_metrics.md).

**Inside the training range, POD-Galerkin and the FNO are worth using here. Above it, neither is.**

## What each method needs

<!-- begin needs -->
| Method | Needs in advance | Needs for a prediction | Time per run |
|---|---|---|---|
| POD-Galerkin | 64 runs, equations | start field, Reynolds number | 0.56 to 1.1 s |
| FNO | 64 runs | start field, Reynolds number | 0.6 to 1 s |
| DMD | nothing | the run up to T | 0.077 to 0.095 s, plus the run up to T |
| Coarse solver, 225 rings, 192 angles, 80 steps | equations | start field, Reynolds number | 39 to 59 s |
| Reference solver | equations | start field, Reynolds number | 50 to 72 s |
<!-- end needs -->

Times are for one run over [0, 2T] on one thread, as ranges over five machines. For DMD they cover the fit and the forecast.

## Errors

Median and maximum over the 32 runs of each test split. For the FNO, the median is given as mean and standard deviation over five seeds, and the maximum is the worst run of any seed. The exact mean flow has a velocity error of one. [New test runs](cylinder_retest.md) show how far the medians depend on the choice of runs, which matters most for POD-Galerkin on (T, 2T] inside the training range.

<!-- begin errors -->
| Reynolds number | Method | Velocity, [0, T] | Velocity, (T, 2T] | Strouhal number | Mean drag | Lift amplitude |
|---|---|---|---|---|---|---|
| Interpolation | POD-Galerkin | 0.021 / 0.057 | 0.051 / 0.17 | 0.0011 / 0.0028 | 0.0025 / 0.013 | 0.019 / 0.078 |
| Interpolation | FNO | 0.03 ± 0.0007 / 0.15 | 0.036 ± 0.001 / 0.22 | 0.0015 ± 0.0004 / 0.016 | 0.028 ± 0.009 / 0.12 | 0.046 ± 0.01 / 1 |
| Interpolation | DMD | given | 0.011 / 0.29 | 0.00016 / 0.0062 | 0.0041 / 0.05 | 0.0012 / 0.1 |
| Interpolation | Coarse solver | 0.0079 / 0.012 | 0.0089 / 0.017 | 3.4e-05 / 4.5e-05 | 7.9e-05 / 0.00043 | 0.00014 / 0.00019 |
| Extrapolation | POD-Galerkin | 0.13 / 0.25 | 1.2 / 1.9 | 0.033 / 0.066 | 0.096 / 0.14 | 0.028 / 0.043 |
| Extrapolation | FNO | 0.17 ± 0.01 / 0.51 | 0.56 ± 0.04 / 1.6 | 0.0072 ± 0.003 / 0.027 | 0.064 ± 0.04 / 0.31 | 0.11 ± 0.03 / 0.27 |
| Extrapolation | DMD | given | 0.026 / 0.4 | 0.00054 / 0.012 | 0.0086 / 0.043 | 0.0023 / 0.062 |
| Extrapolation | Coarse solver | 0.014 / 0.021 | 0.026 / 0.035 | 2.4e-05 / 5e-05 | 0.0009 / 0.0016 | 0.00036 / 0.0048 |
<!-- end errors -->

![Error against time per run and against Reynolds number](figures/cylinder_comparison.png)

The validation score is the typical velocity error on (0, T]. In the right panel the FNO is averaged over its seeds.

## Against a solver of equal accuracy

A speedup over the reference would compare a cheap inaccurate method with an expensive accurate one. As for the Burgers equation, each surrogate is therefore compared with the solver that has the least work among those with a validation score at least as good. The rule was fixed before any surrogate was scored.

<!-- begin match -->
| Surrogate | Its score | Matched coarse solver | Its score | Surrogate | Coarse solver | Speedup of the surrogate |
|---|---|---|---|---|---|---|
| POD-Galerkin | 0.022 | 225 rings, 192 angles, 80 steps | 0.008 | 0.56 to 1.1 s | 39 to 59 s | 37 to 100 |
| FNO | 0.028 | 225 rings, 192 angles, 80 steps | 0.008 | 0.6 to 1 s | 39 to 59 s | 57 to 65 |
<!-- end match -->

- **The advantage is real, but its size is rough.** The matched solver is more accurate than needed, and it is not tuned for speed ([limitations.md](limitations.md#the-cylinder-flow)). Both make the speedup look larger. To change the conclusion, a solver as accurate as the surrogate would have to be faster than the matched one by the factor in the last column.
- **It holds inside the training range only,** because the validation runs lie there. Above it, the matched solver stays accurate and the surrogates do not.

## Cost on each machine

<!-- begin machines -->
| Machine | Reference (s) | Matched solver (s) | POD-Galerkin (s) | FNO (s) | DMD (s) |
|---|---|---|---|---|---|
| 1: INTEL(R) XEON(R) PLATINUM 8573C | 64.9 | 50 | 1.06 | 0.794 | 0.0954 |
| 2: AMD EPYC 7763 64-Core Processor | 72.2 | 58.8 | 0.563 | 1.03 | 0.0951 |
| 3: Intel(R) Xeon(R) 6975P-C | 50.3 | 39.3 | 1.05 | 0.6 | 0.077 |
| 4: Intel(R) Xeon(R) 6975P-C | 50.4 | 38.9 | 1.04 | 0.659 | 0.082 |
| 5: Intel(R) Xeon(R) 6975P-C | 50 | 39.1 | 1.04 | 0.655 | 0.0814 |
<!-- end machines -->

The reference is the solver that made the datasets. The five hosted machines have three types of processor. Every machine timed every method, and the numbers are medians of 3 repetitions for the solvers and the FNO, and of 7 for POD-Galerkin and DMD. The reduced models and networks were stand-ins of the same size with other numbers in them, because the trained ones and their 10 GB of data are not on these machines. The work does not depend on the numbers.

POD-Galerkin and the FNO change places between machines, so neither is faster in general.

## Offline cost of POD-Galerkin

<!-- begin offline -->
| Machine | Training runs (min) | Assembly (s) | Runs to break even with the reference | Runs to break even with the matched solver |
|---|---|---|---|---|
| 1 | 72 | 12.5 | 68 | 89 |
| 2 | 80 | 9.8 | 68 | 83 |
| 3 | 56 | 9.1 | 69 | 88 |
| 4 | 56 | 9.1 | 69 | 89 |
| 5 | 55 | 9.2 | 69 | 88 |
<!-- end offline -->

- **Training runs** are 64 runs to T, each with the time before it in which its start field is made. Their time is computed from that of one full run.
- **Not included** are the computation of the POD basis, which was not timed on these machines, and the validation runs and trials of the tuning.
- **For the FNO no such number is given,** because its training was timed on other hardware, a laptop GPU. It needs the same training runs and then hours of training ([cylinder_fno.md](cylinder_fno.md#search-result)), so it pays off later than POD-Galerkin.

A surrogate therefore makes sense for studies with hundreds of runs at Reynolds numbers in one range. For a few runs the solver is cheaper.

## Cost against rank

The best validation score of each rank and the solver that matches it. Only rank 120 was tested on the test splits.

<!-- begin ranks -->
| Rank | Stored model (MB) | Best score | Time per run | Matched coarse solver | Speedup |
|---|---|---|---|---|---|
| 20 | 12 | 0.266 | 0.037 to 0.047 s | 80 rings, 96 angles, 40 steps | 79 to 130 |
| 40 | 24 | 0.052 | 0.054 to 0.068 s | 160 rings, 192 angles, 80 steps | 480 to 660 |
| 60 | 37 | 0.050 | 0.092 to 0.12 s | 160 rings, 192 angles, 80 steps | 290 to 360 |
| 80 | 51 | 0.052 | 0.2 to 0.24 s | 160 rings, 192 angles, 80 steps | 120 to 210 |
| 120 | 84 | 0.022 | 0.56 to 1.1 s | 225 rings, 192 angles, 80 steps | 37 to 100 |
<!-- end ranks -->

Rank 40 is much cheaper than rank 120 and has about twice its error. Ranks 60 and 80 cost more than rank 40 and are hardly better.

## Worst runs

This was examined after the tests and played no part in any choice. Every run starts from shedding that was made at another Reynolds number, so the flow first has to adapt. The table gives the rank correlation, over the 32 runs of a split, of the velocity error with the Reynolds number of the run and with the size of that change. The error is on [0, T], for DMD on (T, 2T], and for the FNO it is averaged over the seeds.

<!-- begin worst -->
| Reynolds number | Method | Correlation with Re | Correlation with the change of Re | Largest error | Its Re | Its change of Re |
|---|---|---|---|---|---|---|
| Interpolation | POD-Galerkin | -0.10 | 0.34 | 0.057 | 66 | 62 |
| Interpolation | FNO | 0.12 | 0.78 | 0.14 | 69 | 59 |
| Interpolation | DMD | -0.11 | 0.74 | 0.29 | 134 | 73 |
| Extrapolation | POD-Galerkin | 0.95 | 0.22 | 0.25 | 173 | 37 |
| Extrapolation | FNO | 0.97 | 0.36 | 0.41 | 179 | 106 |
| Extrapolation | DMD | 0.25 | 0.94 | 0.4 | 141 | 79 |
<!-- end worst -->

- **DMD fails where the flow is still adapting.** Its error follows the size of the change closely in both splits. A linear model fitted to a flow that has not settled does not describe the shedding that comes later.
- **The FNO has the same weakness inside the training range.** Runs with a large change are rarer in training than runs with a small one, which may be the reason. This was not tested.
- **Above the training range, the Reynolds number itself decides** for POD-Galerkin and the FNO. The error grows with the distance from the training range.
- **POD-Galerkin depends less on the start than the other two.** Its equations describe the change of the flow as well as the shedding.

A correlation over 32 runs is a hint and not a proof. On [new runs](cylinder_retest.md#the-claims-about-single-runs) POD-Galerkin again depended least on the start. Inside the training range it depended on it more than here, and the FNO less.

## Next to the Burgers equation

A solver of equal accuracy is chosen by the same rule in both problems. A speedup below one means that the surrogate is slower. The last column divides the typical error on [0, T] outside the training range by that inside. The two problems use different errors, so only this ratio is comparable.

<!-- begin problems -->
| Problem | Method | Speedup over the reference | Speedup over a solver of equal accuracy | Error outside the training range over error inside |
|---|---|---|---|---|
| Burgers | POD-Galerkin | 2.7 to 4.1 | 0.028 to 0.043 | 120 |
| Cylinder | POD-Galerkin | 48 to 130 | 37 to 100 | 6.3 |
| Burgers | FNO | 0.57 to 0.6 | 0.006 to 0.0063 | 30 |
| Cylinder | FNO | 70 to 84 | 57 to 65 | 5.4 |
<!-- end problems -->

- **The comparison with the full solver is reversed.** A run of the Burgers equation takes a coarse solver milliseconds. The cylinder flow needs a fine grid at the wall, a long wake and small steps, and a solver that saves on any of these loses accuracy quickly or blows up.
- **POD has something to gain here.** The random fields of the Burgers equation have no preferred place, so its POD modes are close to Fourier modes. The wake has a fixed place and an almost periodic motion.
- **DMD suits this flow and not the other.** Its typical forecast error is small here even above the training range, because it sees the run itself.
- **What does not change is the failure outside the training range.** In both problems POD-Galerkin and the FNO become several times less accurate there, and nothing in their typical error inside it gives a warning.
