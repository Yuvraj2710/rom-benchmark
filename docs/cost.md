# Cost of the full solver and the surrogates

The numbers come from [results/cost_linear/](../results/cost_linear), one file per machine. The machines are hosted runners, started by the [cost workflow](../.github/workflows/cost.yml). Each one measures every method, because a speedup only has a meaning when both times come from the same processor.

## What is counted

- **One thread** for everything, and no file access inside a timed part.
- **Online time** is one run over [0, 2T] from the initial field to all saved times on the stored grid. For POD-Galerkin it includes the projection and the expansion back to the grid. For the FNO it includes the interpolation to that grid. The median of 15 repetitions is used, after one untimed run for the C++ programs and the FNO.
- **Offline time** of POD-Galerkin is the training data, the SVD and the assembly of the reduced operators. The time of the training data is computed from the time of one full run: 256 runs that end at T, half of a full run. The search for the rank is not included ([tuning.md](tuning.md)).
- **Runs to break even** is the number of new runs after which POD-Galerkin, including its offline time, is cheaper than the full solver.
- **Stored model** is the size of the arrays that the online phase needs. It is not the peak memory of the program.

## Online cost of the chosen models

<!-- begin online -->
| Machine | Reference solver (s) | POD-Galerkin (s) | Speedup | FNO (s) | Speedup | DMD forecast (s) |
|---|---|---|---|---|---|---|
| 1: AMD EPYC 9V74 80-Core Processor | 0.207 | 0.050 | 4.1 | 0.350 | 0.6 | 9.7e-04 |
| 2: AMD EPYC 9V74 80-Core Processor | 0.204 | 0.050 | 4.0 | 0.355 | 0.6 | 9.7e-04 |
| 3: INTEL(R) XEON(R) PLATINUM 8573C | 0.232 | 0.074 | 3.1 | 0.386 | 0.6 | 9.6e-04 |
| 4: Intel(R) Xeon(R) 6975P-C | 0.178 | 0.066 | 2.7 | 0.307 | 0.6 | 7.6e-04 |
| 5: INTEL(R) XEON(R) PLATINUM 8573C | 0.239 | 0.080 | 3.0 | 0.404 | 0.6 | 9.4e-04 |
<!-- end online -->

The reference solver is the one that made the datasets. A speedup below one means that the surrogate is slower.

The DMD column covers only the forecast on (T, 2T]. DMD needs the run up to T first, which the full solver must provide. A forecast can therefore at best halve the cost of a run, whatever the time in the table.

## Offline cost

<!-- begin offline -->
| Machine | Training runs (s) | SVD (s) | Assembly (s) | Runs to break even | DMD fit (s) |
|---|---|---|---|---|---|
| 1 | 26 | 2.4 | 0.029 | 185 | 5.5e-03 |
| 2 | 26 | 2.5 | 0.029 | 187 | 5.5e-03 |
| 3 | 30 | 2.5 | 0.034 | 204 | 6.3e-03 |
| 4 | 23 | 2.4 | 0.026 | 227 | 4.7e-03 |
| 5 | 31 | 2.7 | 0.043 | 211 | 6.6e-03 |
<!-- end offline -->

DMD is fitted again for every run, so its fit is part of the cost of each forecast.

## Cost against rank

<!-- begin ranks -->
| Rank | Stored model (MB) | Time per run (s) | Speedup over the full solver |
|---|---|---|---|
| 11 | 0.10 | 0.0005 to 0.0007 | 334 to 406 |
| 21 | 0.21 | 0.0015 to 0.0020 | 115 to 126 |
| 41 | 0.62 | 0.0071 to 0.0094 | 25 to 28 |
| 61 | 1.42 | 0.0207 to 0.0280 | 8.5 to 9.2 |
| 81 | 2.82 | 0.0504 to 0.0804 | 2.7 to 4.1 |
| 101 | 4.99 | 0.1069 to 0.2329 | 0.8 to 1.9 |
| 121 | 8.14 | 0.1731 to 0.3965 | 0.5 to 1.2 |
| 141 | 12.45 | 0.2736 to 0.6179 | 0.3 to 0.8 |
<!-- end ranks -->

![Speedup against rank](figures/cost_against_rank.png)

## What the numbers show

- **The speedup only exists against the accurate reference solver.** The same solver on a coarse grid is both faster and, for the typical run, more accurate than POD-Galerkin ([coarse_solver.md](coarse_solver.md)). The other points here must be read with this in mind.
- **The FNO is slower than the reference solver on one CPU thread.** The reason is the amount of arithmetic, which is several times that of the reference solver ([operations.md](operations.md)).
- **Even against the reference solver, the speedup of POD-Galerkin at the chosen rank is modest.** One-dimensional Burgers is cheap to solve, and the work of a reduced step grows with the cube of the rank. Large speedups exist only at low ranks, where the error is much larger ([linear_results.md](linear_results.md)).
- **POD-Galerkin pays off only for many runs.** The training data dominates the offline cost.
- **The limit on the rank was reasonable.** The tuning allowed no rank above 81 because early timings put the full solver ahead soon after it. On every machine POD-Galerkin is still faster at 81, and at the largest rank measured it is slower.
- **Where the advantage ends depends on the machine.** On the Intel machines the full solver catches up near rank 100, on the AMD machines between 121 and 141. The repetitions on one machine agree much better than that. A single speedup without its hardware would be misleading.

## Limits

- **Comparisons across languages are only indicative.** The full solver and the online phase of POD-Galerkin are C++. The SVD, the assembly and DMD use NumPy, and the FNO uses PyTorch. [operations.md](operations.md) compares the methods without a clock.
- **The runners are virtual machines on shared hardware.** The type of processor cannot be chosen, and another start of the workflow can give other machines.
- **The FNO was timed on one thread and one run at a time.** This treats all methods alike, but a GPU that predicts many runs at once is where a network is used best. That was not measured. Training used a GPU, and its time was only measured on a busy machine ([fno_results.md](fno_results.md)).
