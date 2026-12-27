# Cost of the full solver, POD-Galerkin and DMD

The numbers come from [results/cost_linear/](../results/cost_linear), one file per machine. The machines are hosted runners, started by the [cost workflow](../.github/workflows/cost.yml). Each one measures every method, because a speedup only has a meaning when both times come from the same processor.

## What is counted

- **One thread** for everything, and no file access inside a timed part.
- **Online time** is one run over [0, 2T] from the initial field to all saved times on the stored grid. For POD-Galerkin it includes the projection and the expansion back to the grid. The median of 15 repetitions is used, after one untimed run for the C++ programs.
- **Offline time** of POD-Galerkin is the training data, the SVD and the assembly of the reduced operators. The time of the training data is computed from the time of one full run: 256 runs that end at T, half of a full run. The search for the rank is not included ([tuning.md](tuning.md)).
- **Runs to break even** is the number of new runs after which POD-Galerkin, including its offline time, is cheaper than the full solver.
- **Stored model** is the size of the arrays that the online phase needs. It is not the peak memory of the program.

## Online cost of the chosen models

<!-- begin online -->
| Machine | Full solver (s) | POD-Galerkin (s) | Speedup | DMD forecast (s) |
|---|---|---|---|---|
| 1: Intel(R) Xeon(R) 6975P-C | 0.181 | 0.064 | 2.8 | 7.4e-04 |
| 2: AMD EPYC 7763 64-Core Processor | 0.251 | 0.056 | 4.5 | 1.1e-03 |
| 3: AMD EPYC 7763 64-Core Processor | 0.252 | 0.066 | 3.8 | 1.1e-03 |
| 4: AMD EPYC 9V74 80-Core Processor | 0.208 | 0.050 | 4.2 | 9.7e-04 |
| 5: INTEL(R) XEON(R) PLATINUM 8573C | 0.237 | 0.072 | 3.3 | 9.0e-04 |
<!-- end online -->

The DMD column covers only the forecast on (T, 2T]. DMD needs the run up to T first, which the full solver must provide. A forecast can therefore at best halve the cost of a run, whatever the time in the table.

## Offline cost

<!-- begin offline -->
| Machine | Training runs (s) | SVD (s) | Assembly (s) | Runs to break even | DMD fit (s) |
|---|---|---|---|---|---|
| 1 | 23 | 2.4 | 0.030 | 220 | 4.7e-03 |
| 2 | 32 | 2.9 | 0.034 | 180 | 7.1e-03 |
| 3 | 32 | 2.9 | 0.034 | 190 | 7.0e-03 |
| 4 | 27 | 2.5 | 0.029 | 185 | 5.5e-03 |
| 5 | 30 | 2.7 | 0.039 | 201 | 6.0e-03 |
<!-- end offline -->

DMD is fitted again for every run, so its fit is part of the cost of each forecast.

## Cost against rank

<!-- begin ranks -->
| Rank | Stored model (MB) | Time per run (s) | Speedup over the full solver |
|---|---|---|---|
| 11 | 0.10 | 0.0005 to 0.0007 | 349 to 411 |
| 21 | 0.21 | 0.0015 to 0.0019 | 120 to 132 |
| 41 | 0.62 | 0.0069 to 0.0090 | 26 to 28 |
| 61 | 1.42 | 0.0201 to 0.0294 | 8.6 to 9.5 |
| 81 | 2.82 | 0.0498 to 0.0716 | 2.8 to 4.5 |
| 101 | 4.99 | 0.1053 to 0.2284 | 0.8 to 2.2 |
| 121 | 8.14 | 0.1706 to 0.3934 | 0.5 to 1.3 |
| 141 | 12.45 | 0.2701 to 0.6195 | 0.3 to 0.8 |
<!-- end ranks -->

![Speedup against rank](figures/cost_against_rank.png)

## What the numbers show

- **The speedup at the chosen rank is modest.** One-dimensional Burgers is cheap to solve, and the work of a reduced step grows with the cube of the rank. Large speedups exist only at low ranks, where the error is much larger ([linear_results.md](linear_results.md)).
- **POD-Galerkin pays off only for many runs.** The training data dominates the offline cost.
- **The limit on the rank was reasonable.** The tuning allowed no rank above 81 because early timings put the full solver ahead soon after it. On every machine POD-Galerkin is still faster at 81, and at the largest rank measured it is slower.
- **Where the advantage ends depends on the machine.** On the Intel machines the full solver catches up near rank 100, on the AMD machines between 121 and 141. The repetitions on one machine agree much better than that. Even two machines with the same type of processor differ by more than a tenth at the chosen rank. A single speedup without its hardware would be misleading.

## Limits

- **The full solver is more accurate than it needs to be for this comparison.** Its grid and time step keep the error below 1e-6 at the lowest viscosity. A coarser solver with the error of the reduced model would be faster, so these speedups are upper bounds in that sense.
- **Comparisons across languages are only indicative.** The full solver and the online phase of POD-Galerkin are C++. The SVD, the assembly and DMD use NumPy.
- **The runners are virtual machines on shared hardware.** The type of processor cannot be chosen, and another start of the workflow can give other machines.
- **The FNO is missing.** It was trained on a GPU, which these machines do not have.
