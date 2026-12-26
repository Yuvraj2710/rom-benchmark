# Error metrics

All methods are measured with the functions in [metrics.py](../python/rom_benchmark/metrics.py). Each gives one value per run and saved time.

| Metric | Definition | Sign |
|---|---|---|
| Relative L2 error | norm of the error divided by the norm of the reference at the same time | none |
| Energy error | predicted energy over true energy, minus one | negative: too much damping |
| Largest slope error | largest absolute slope over the true one, minus one | negative: front too smooth |
| Front position error | distance between the steepest descents of prediction and reference | none |

- **Normalization.** The flow decays, so dividing by the initial norm would make late errors look small. Every relative error is divided by the reference at the same time.
- **Error growth.** Errors are kept as functions of time. Averages are given separately for [0, T] and (T, 2T].
- **Front position.** The position is where the slope is most negative, refined below the grid spacing with a parabola. A run often holds several shocks, and the strongest one can change from one shock to another. The predicted front is therefore searched only within pi/8 on either side of the true one. This caps the error at pi/8: a method that has lost the front entirely gets a value up to pi/8, not a meaningful distance. At high viscosity there is no shock in the strict sense, and the metric still follows the steepest point.
- **Broken runs.** A prediction that is not finite has an infinite error. Tables show the number of such runs next to the statistics, and they are never dropped.
- **Statistics.** Results over runs are given as median, 90th percentile and maximum of absolute values. The mean is avoided because a few failed runs would dominate it.
