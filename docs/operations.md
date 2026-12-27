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
