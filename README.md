# rom-benchmark

[![CI](https://github.com/Yuvraj2710/rom-benchmark/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Yuvraj2710/rom-benchmark/actions/workflows/ci.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/Yuvraj2710/rom-benchmark/branch/main/graph/badge.svg)](https://codecov.io/gh/Yuvraj2710/rom-benchmark)

When is a surrogate model worth using instead of the solver it was trained on? This benchmark compares POD-Galerkin, dynamic mode decomposition (DMD) and the Fourier neural operator (FNO) on two problems, for accuracy, cost and failure outside the training range. The answer depends on the problem:

- **One-dimensional viscous Burgers equation: none of the three is worth using.** The same solver on a coarse grid is faster than POD-Galerkin and the FNO, needs no training data, and has a lower typical error inside the training range of viscosity. With a somewhat finer grid it is more accurate than all three on every task and still faster than POD-Galerkin and the FNO.
- **Two-dimensional flow past a cylinder: POD-Galerkin and the FNO are worth using, but only inside the training range.** There they are at least 37 times faster than the cheapest tested solver that is as accurate. The further the Reynolds number lies above that range, the more both lose the shedding phase, and for a new run there the solver remains the only safe choice.

## Results for the Burgers equation

Typical relative L2 error on unseen runs, and time for one run on one CPU thread:

<!-- begin headline -->
| Method | Unseen field and viscosity | Viscosity below the training range | Time beyond training | Both | Time per run |
|---|---|---|---|---|---|
| POD-Galerkin | 8.4e-05 | 1.0e-02 | 4.3e-05 | 7.3e-03 | 50 to 80 ms |
| FNO | 2.9e-04 | 8.8e-03 | 3.5e-04 | 1.6e-02 | 307 to 404 ms |
| DMD | not possible | not possible | 8.8e-04 | 2.6e-01 | needs the run up to T |
| Full solver, 96 points | 4.0e-05 | 2.1e-02 | 1.6e-06 | 1.7e-02 | 1.9 to 2.4 ms |
<!-- end headline -->

Errors are medians over 64 test runs, for the FNO averaged over five training seeds. Times are ranges over five machines. The programs are in C++, NumPy and PyTorch, so times across methods are only indicative. [Operation counts](docs/operations.md) give the same picture without a clock. The [full comparison](docs/comparison.md) adds worst runs, energy, slopes and front positions.

![Error against time per run](docs/figures/coarse_error_against_time.png)

- **POD-Galerkin** is the most accurate surrogate overall. Its error is almost entirely that of its basis, which has too few modes for steep fronts. It is faster than the accurate reference solver, but not faster than a solver of equal accuracy ([cost](docs/coarse_solver.md)).
- **The FNO** places fronts best inside the training range without knowing the equation. It does the most arithmetic and is slower than the reference solver on one thread. Its error grows for low viscosities and for fronts steeper than those in training.
- **DMD** can only continue a run that it has already seen. It is good for short forecasts and fails when the later flow contains new shapes.
- **The FNO needs far more data than POD-Galerkin.** Its typical error falls by about a factor of ten from 32 to 256 training runs, while that of POD-Galerkin does not fall ([training size](docs/training_size.md)).
- **A search for a better FNO gave no clear gain.** Conserving the mean, an energy term, several saved times per call and training on rollouts were tried by rules fixed in advance. The chosen version was tested once on new runs, and most errors showed no clear difference ([search](docs/improved_fno.md)).
- **Separate POD bases for smooth and steep fields lower the typical error of POD-Galerkin by a factor of about 27 for unseen fields and viscosities.** They hardly help below the training range or in the worst runs. Plain Fourier modes of the same rank do better without training data, and the solver with 192 points keeps the lower relative L2 error on every task ([separate bases](docs/local_bases.md)).
- **A learned correction makes the solver with 96 points much more accurate, but a finer grid is the better choice.** With the correction it takes about as long as the solver with 192 points, whose relative L2 error is lower on every task. By the rule fixed in advance the correction still counts as useful on one of four tasks, by a margin of at most 3 percent in time ([learned correction](docs/learned_correction.md)).
- **Lower viscosity is much harder than later time** for POD-Galerkin and the FNO.

[Why the worst runs fail](docs/failures.md) tests an explanation for each method and lists the ones that were rejected.

A smooth, periodic, one-dimensional problem is the best case for a spectral solver, which is why a second problem was added.

## Results for the flow past a cylinder

Typical velocity error on unseen runs, divided by the size of the velocity fluctuations, and time for one run on one CPU thread:

<!-- begin cylinder headline -->
| Method | Re in the training range, [0, T] | Same, (T, 2T] | Re above it, [0, T] | Same, (T, 2T] | Time per run |
|---|---|---|---|---|---|
| POD-Galerkin | 0.021 | 0.051 | 0.13 | 1.2 | 0.56 to 1.1 s |
| FNO | 0.03 | 0.036 | 0.17 | 0.56 | 0.6 to 1 s |
| DMD | not possible | 0.011 | not possible | 0.026 | needs the run up to T |
| Coarse solver, 225 rings | 0.0079 | 0.0089 | 0.014 | 0.026 | 39 to 59 s |
| Reference solver | reference | reference | reference | reference | 50 to 72 s |
<!-- end cylinder headline -->

The exact mean flow has an error of one, and a flow with an unrelated phase about 1.4. Errors are medians over 32 test runs, for the FNO averaged over five training seeds. Times are ranges over five machines. The coarse solver is the cheapest tested one whose validation error is no larger than those of POD-Galerkin and the FNO. The [full comparison](docs/cylinder_comparison.md) adds shedding frequency, drag, lift, worst runs and offline cost.

<!-- begin cylinder retest -->
On 128 new test runs, 12 of 13 main statements about this flow [held](docs/cylinder_retest.md). The typical error of POD-Galerkin on (T, 2T] inside the training range was 0.072 there, against 0.051 in the table.
<!-- end cylinder retest -->

![Error against time per run and against Reynolds number](docs/figures/cylinder_comparison.png)

- **The solver is expensive here.** It must resolve a thin layer at the wall and a long wake with small time steps. Coarser grids lose the shedding phase or blow up ([coarse solvers](docs/cylinder_coarse.md)).
- **POD-Galerkin pays off after about 70 to 90 new runs,** if its training runs are not needed for anything else. A few modes hold most of the motion ([linear methods](docs/cylinder_linear.md)).
- **The FNO is about as good as POD-Galerkin inside the training range,** but gives lift amplitudes up to about twice too large at low Reynolds numbers ([FNO](docs/cylinder_fno.md)).
- **DMD continues a run accurately** once it has seen half of it, unless the flow is still adapting to its Reynolds number.

[What this benchmark does not show](docs/limitations.md) lists the limits of both results.

## How far the numbers can be trusted

- The Burgers solver is [checked](docs/solver.md) against exact solutions and conservation laws, the [cylinder solver](docs/cylinder_solver.md) against a constructed solution and published values.
- The datasets ([Burgers](docs/datasets.md), [cylinder](docs/cylinder_datasets.md)) are regenerated by a script and compared with recorded checksums.
- Every method had the same [tuning budget](docs/tuning.md), on validation data only. The test sets played no part in any choice.
- The main statements were checked again on new test runs, for the [Burgers equation](docs/retest.md) and the [cylinder flow](docs/cylinder_retest.md). The claims were written down before the runs were made, and the one that failed is reported.
- Every table and figure is generated from the files in `results/`, which record seed, source version, library versions and hardware. CI fails if a table or figure does not match them.

Details are in [POD-Galerkin](docs/pod_galerkin.md), [POD](docs/pod.md), [DMD](docs/dmd.md), [FNO](docs/fno.md), their results ([linear methods](docs/linear_results.md), [FNO](docs/fno_results.md)), [metrics](docs/metrics.md) and [cost](docs/cost.md). The errors for the cylinder flow are defined in [their own page](docs/cylinder_metrics.md).

## Build and test

You need CMake 3.24 or newer, a C++17 compiler and [uv](https://docs.astral.sh/uv/). Eigen and Catch2 are downloaded at fixed versions.

```sh
cmake -S cpp -B build
cmake --build build
ctest --test-dir build --output-on-failure
uv run --locked --extra fno pytest
```

The Python tests run programs from the C++ build, so build first. Set `ROM_BUILD_DIR` if the build is not in `build/`.

## Reproduce

Rebuild every table and figure from the committed results files:

```sh
uv run --locked --extra fno python scripts/build_report.py
```

Repeat the measurements themselves, in this order:

```sh
alias run="uv run --locked --extra fno python"
run scripts/verify_solver.py
run scripts/study_design.py
run scripts/generate_data.py
run scripts/study_projection.py
run scripts/study_stability.py
run scripts/tune_linear.py
run scripts/evaluate_linear.py
run scripts/tune_fno.py       # hours, even on a GPU
run scripts/train_fno.py      # hours, even on a GPU
run scripts/evaluate_fno.py
run scripts/study_coarse.py
run scripts/study_failures.py
run scripts/retest_models.py
run scripts/study_training_size.py  # hours, even on a GPU
run scripts/search_fno.py     # hours, even on a GPU
run scripts/train_improved_fno.py   # hours, even on a GPU
run scripts/evaluate_improved_fno.py  # refuses to replace existing results
run scripts/search_local_bases.py
run scripts/evaluate_local_bases.py  # refuses to replace existing results
run scripts/search_learned_correction.py
run scripts/train_correction.py
run scripts/evaluate_correction.py  # refuses to replace existing results
run scripts/verify_cylinder.py
run scripts/study_cylinder_design.py
run scripts/study_cylinder_rings.py
run scripts/generate_cylinder_data.py  # an hour and 10 GB
run scripts/study_cylinder_coarse.py
run scripts/study_cylinder_coarse.py --finer
run scripts/tune_cylinder_linear.py
run scripts/evaluate_cylinder_linear.py  # refuses to replace existing results
run scripts/search_cylinder_fno.py  # hours, even on a GPU
run scripts/train_cylinder_fno.py   # hours, even on a GPU
run scripts/evaluate_cylinder_fno.py  # refuses to replace existing results
run scripts/study_cylinder_lift.py
run scripts/generate_cylinder_data.py --new  # more than an hour and 9 GB
run scripts/retest_cylinder.py  # refuses to replace existing results
```

The cost measurements are `scripts/measure_cost.py`, `scripts/measure_local_cost.py`, `scripts/measure_correction_cost.py` and `scripts/measure_cylinder_cost.py`. The published numbers come from the [cost workflow](.github/workflows/cost.yml), which runs them on five hosted machines. Training on a GPU does not give identical weights each time, so FNO results will differ slightly.

## Layout

| Folder | Content |
|---|---|
| `cpp/` | Full-order solvers, data generation, POD-Galerkin online phase, timing |
| `python/` | POD basis, DMD, FNO, metrics and tables |
| `scripts/` | One script per measurement and per figure |
| `tests/` | Catch2 and pytest tests |
| `data/` | Generated datasets, not committed |
| `results/` | Results files that every number and figure is read from |
| `docs/` | Methods, results and data format |

The project rules are in [CONTRIBUTING.md](CONTRIBUTING.md).
