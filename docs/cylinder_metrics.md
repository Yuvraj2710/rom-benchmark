# Metrics and tuning for the cylinder flow

These rules were written before any method was applied to the cylinder data. They follow [metrics.md](metrics.md) and [tuning.md](tuning.md), with the changes below.

## Errors

All methods predict the vorticity, and [cylinder_metrics.py](../python/rom_benchmark/cylinder_metrics.py) computes everything from it with the same linear maps. Each run gives five errors:

| Metric | Definition |
|---|---|
| Velocity on [0, T] and on (T, 2T] | L2 norm of the velocity error, averaged over the saved times |
| Strouhal number | relative error of the shedding frequency on (T, 2T] |
| Mean drag | relative error on (T, 2T] |
| Lift amplitude | relative error on (T, 2T], from the root mean square of the lift |

- **Scale of the velocity error.** It is divided by the root mean square norm of the velocity fluctuations in the second half of the run. The usual relative error would divide by the whole velocity, most of which is the mean flow. Any method that gives a steady wake would then look accurate. Here, the exact mean flow has an error of one.
- **Region.** The norm covers the flow up to the radius of 20 where the damping of the wake starts. It is weighted with the area, so the many points at the wall do not dominate.
- **A shifted phase.** A prediction with slightly wrong frequency drifts out of phase, and its velocity error grows to about 1.4 although each single picture looks right. The last three metrics do not depend on the phase. Both kinds are needed: the first says whether the state at a given time is right, the others whether the long-time behaviour is.
- **Whole periods.** The last three are measured between the first and the last upward pass of the lift through its mean, in the reference and in the prediction. A prediction with fewer than two periods on (T, 2T] has stopped shedding, and these errors are infinite.
- **Broken runs** have infinite errors and are counted, as before. Results are median, 90th percentile and maximum over runs.

## Tuning

- **Score.** Mean velocity error on (0, T], median over the 16 validation runs. The fluctuations that scale it are those on (T/2, T], so nothing after T is used.
- **Budget.** 20 configurations for each method.
- **Test.** Each test split is used once per method, after all choices.

## Coarse solvers

As in [coarse_solver.md](coarse_solver.md), every surrogate is compared with the same solver on coarser grids and with larger steps.

- **Configurations.** 40, 57, 80, 113 and 160 rings, 32, 48, 64, 96 and 128 angles, and 10, 20 and 40 steps per saved time (time steps of 0.04, 0.02 and 0.01), 75 in total. The domain is that of the reference.
- **Finer configurations, added later.** The best of these had a validation score of 0.093, so a more accurate surrogate would have had no baseline. Six more were added before any surrogate was scored: 113, 160 and 225 rings with 128 and 192 angles, all with 80 steps per saved time (a time step of 0.005).
- **Same task.** A run starts from the stored field, moved to the coarse grid, and all its saved fields are moved back to the stored grid.
- **Failures.** A run that blows up counts as broken. A configuration for which half of the validation runs blow up is recorded as failed and is not run on the test splits.
- **Matching.** The baseline of a surrogate is the configuration with the least work whose validation score is at most that of the surrogate. Work is steps times rings times angles times the logarithm of the angles. No test data is used for this.
- **Not a tuned method.** All configurations that did not fail are run on the test splits, because together they show what the solver can do at each cost.
- **DMD is not matched.** It sees the run up to T, so its score comes from a different task.

The results are in [cylinder_coarse.md](cylinder_coarse.md).
