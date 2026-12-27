# Operations and stored numbers

Measured times depend on the processor, the language and the care taken with each program ([cost.md](cost.md)). Counting operations removes these influences. The counts are formulas from the algorithms, in [operations.py](../python/rom_benchmark/operations.py).

## What is counted

- One operation is one real multiplication or addition. A complex multiplication with an addition counts as eight.
- One run covers [0, 2T] and ends with all saved times on the output grid, as in the timings. The reference solver gives its own 2048 points, all others 1024.
- Matrix products and Fourier transforms are counted. A real transform of N points counts as 2.5 N log2(N), the usual textbook value. The transform used in the code may need somewhat more or fewer.

What is left out:

- **Vector updates.** In the full solver these are about 10 N operations per evaluation of the nonlinear term, next to 5 N log2(N) that are counted. This is a fifth of the count at 2048 points and a third at 96. In POD-Galerkin they are negligible at the chosen rank.
- **Activations of the FNO.** There is one for roughly every 170 counted operations.
- **The DMD fit.** Its singular value and eigenvalue decompositions are iterative and have no fixed count. The run up to T that it needs is not included either.

Tests compare the counts with the sizes of the actual operators, and the matrix products of the FNO with the counter that PyTorch provides.

## Result

<!-- begin operations -->
| Method | Stored numbers | Operations (millions) | Relative to the reference | Time (ms) | Operations per second (billions) |
|---|---|---|---|---|---|
| Reference solver, 2048 points | 0 | 912 | 1 | 178 to 239 | 3.8 to 5.1 |
| 96 points, 1 step per saved time | 0 | 8 | 0.0084 | 1.89 to 2.44 | 3.1 to 4.1 |
| 192 points, 1 step per saved time | 0 | 11 | 0.012 | 2.75 to 3.56 | 3.1 to 4.0 |
| POD-Galerkin, rank 81 | 352026 | 900 | 0.99 | 50.4 to 80.4 | 11.2 to 17.9 |
| FNO | 753985 | 5046 | 5.5 | 307 to 404 | 12.5 to 16.4 |
| DMD forecast, rank 26 | 53352 | 21 | 0.023 | 0.762 to 0.974 | 21.9 to 28.0 |
<!-- end operations -->

Times are ranges over the five machines of [cost.md](cost.md), on one thread. Stored numbers are what the online phase needs from the offline phase: the basis and the reduced operators, the network parameters, or the modes of one DMD run. The full solver needs none.

## What the counts show

- **POD-Galerkin saves almost no arithmetic over the reference solver.** At the chosen rank both do nearly the same number of operations. Its measured speedup comes from the rate at which a processor does them: a matrix product runs at several times the rate of the transforms in this solver. A faster transform library would reduce this speedup.
- **The coarse solver saves arithmetic.** It does about a hundred times fewer operations than POD-Galerkin, so its advantage does not depend on the language or on tuning of the code. Most of what it does is the interpolation to the output grid.
- **The FNO does the most work.** It needs several times the operations of the reference solver. Its rate on one thread is about that of POD-Galerkin and well above that of the full solver, and it is still the slowest. Hardware with a much higher rate, such as a GPU, can hide this but not remove it.
- **DMD needs few operations, but only for the forecast.** The run up to T that it is fitted to costs half of a full run and is not in the table.
- **Rates explain why times mislead.** Operations per second differ by a large factor between methods on the same machine. Times compare programs, counts compare algorithms, and neither is enough alone.
