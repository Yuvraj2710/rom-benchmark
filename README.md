# rom-benchmark

A benchmark of three surrogate-modeling methods for fluid-type PDEs: POD-Galerkin, dynamic mode decomposition (DMD) and the Fourier neural operator (FNO).

The aim is a comparison of accuracy, cost and failure under extrapolation that a reader can check. It is not meant to show that one method wins.

The full-order solver is [verified](docs/solver.md) and the [datasets](docs/datasets.md) can be regenerated. All three surrogates have been tuned on validation data and measured on the test sets: [POD-Galerkin and DMD](docs/linear_results.md) and the [FNO](docs/fno_results.md). The [cost](docs/cost.md) of the full solver and the three surrogates has been measured. POD-Galerkin is faster than the accurate reference solver, but [the same solver on a coarse grid](docs/coarse_solver.md) is faster still and has a lower typical error. The FNO is slower than the reference solver on one CPU thread. Timings of programs in different languages are only indicative, so [operation counts](docs/operations.md) are given as well. [All methods on all tasks](docs/comparison.md) are compared on one page, and [the worst runs](docs/failures.md) are explained on another.

## Build and test

You need CMake 3.24 or newer, a C++17 compiler and [uv](https://docs.astral.sh/uv/). Eigen and Catch2 are downloaded at fixed versions.

```sh
cmake -S cpp -B build
cmake --build build
ctest --test-dir build --output-on-failure
uv run --locked --extra fno pytest
```

The Python tests run programs from the C++ build, so build first. Set `ROM_BUILD_DIR` if the build is not in `build/`.

## Layout

| Folder | Content |
|---|---|
| `cpp/` | Full-order solver, data generation, POD-Galerkin online phase, timing |
| `python/` | POD basis, DMD, FNO, metrics and plots |
| `tests/` | Catch2 and pytest tests |
| `data/` | Generated datasets, not committed |
| `results/` | Results files that every number and figure is read from |
| `docs/` | Data format and method notes |

The project rules are in [CONTRIBUTING.md](CONTRIBUTING.md).
