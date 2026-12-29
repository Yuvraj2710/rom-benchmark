# Separate POD bases for smooth and steep fields

The error of POD-Galerkin is almost entirely that of its basis ([failures.md](failures.md)), so only a better basis can lower it much. Here the training snapshots are divided into groups by steepness, each group gets its own basis, and the reduced model switches between them during a run. This lowers the typical error a lot inside the training range and hardly at all below it, and plain Fourier modes do better still ([result](#result)). The rules below were written before the first trial. They add to those in [tuning.md](tuning.md#models-improved-after-the-first-test).

## The model

- **Measure of steepness.** The mean square of the second derivative over the mean square of the first. For a single wave it is the square of the wavenumber. In the reduced model it is a weighted sum of squared coefficients, so it needs no grid.
- **Groups.** The training snapshots in [0, T] are sorted by this measure and divided into groups of equal size. Each group has its own POD basis and its own reduced operators.
- **Switching.** The measure of the initial field, taken on the grid, decides the first group. After that it is checked at every saved time. The model moves to a steeper group as soon as the limit is passed, and back only when the measure is 10 percent below the limit, so that it does not alternate between two groups.
- **Transfer.** At a switch the field is projected onto the new basis. This can lose energy but never add any, so the model keeps the stability of POD-Galerkin.
- **Ranks.** The ranks grow by a constant factor from group to group. The mean work of a time step, weighted by the training snapshots in each group, must not exceed that of one basis of rank 81. Ranks are odd, and the largest that satisfy this are used.

## What was known before

Some checks on training runs alone came before these rules. They used no validation or test data.

- **The measure.** Over the training snapshots it had a rank correlation of about 0.94 with the projection error. The mean squared slope reached only about 0.6.
- **The expected gain.** With bases from half of the training runs and rank 81 everywhere, four groups lowered the median projection error of the other half about five times. The error at low viscosity and the largest error did not fall.
- **Fourier modes were better than both** at the same rank, without any training data. A gain from separate bases may therefore only repair a weakness of the POD basis.

## Trials

The budget is 20 configurations. At most 15 are used.

1. **All viscosities (9).** 2, 3 or 4 groups, and a steepest rank that is 1, 1.7 or 3 times the smoothest. Bases from all 256 training runs, scored on the 32 validation runs over (0, T] like in the first tuning. Version 1.0.0 has this score already.
2. **Low viscosity (up to 6).** Version 1.0.0 and the five best others, from the training runs with a viscosity of at least 0.04. They are scored on the 8 validation runs and 64 training runs below 0.04. Only configurations within 20 percent of the lowest score so far take part. Version 1.0.0 always does, as a reference.

The limits between groups are computed again from the runs that are fitted. No damping is used, as in version 1.0.0.

## Choice

Among the configurations of the second step that are within 20 percent of the lowest score on all viscosities, the one with the lowest score at low viscosity is chosen. Version 1.0.0 takes part in the choice on the same terms. These are the rules of the [FNO search](improved_fno.md). POD-Galerkin has no seeds, but a score over 32 runs still depends on the runs.

## Controls

Two models show where a gain comes from. They cannot be chosen, and they do not count as trials because nothing is decided with them.

- **Fourier modes with the chosen groups, limits and ranks.** If this is as good, the separate bases learned nothing useful, and only the changing rank matters.
- **Fourier modes with one basis of rank 81.** If this is as good, the gain does not even need the groups.

## Test

The chosen model is measured once on the two new test splits, next to version 1.0.0, both controls and the solvers with 96 and 192 points. All tasks and errors are reported, also if the model is not better. If version 1.0.0 is chosen, there is nothing new to test.

There is no spread over seeds here. Each run is therefore compared with itself: next to the medians, the page gives the number of runs in which the new model has the lower error.

The work of the model depends on the run, because steep fields use more modes. The operations actually done are reported for each split, including the checks and transfers, and the time is measured on the machines of [cost.md](cost.md).

## Result

### Search

Ten of the 20 configurations were used, counting version 1.0.0 at low viscosity. Only the winner was within 20 percent of the lowest score, so the second step compared it with version 1.0.0 alone.

<!-- begin search -->
| Groups | Ranks, smooth to steep | Score, all viscosities | Operations (millions) | Score, low viscosity |
|---|---|---|---|---|
| 1 (version 1.0.0) | 81 | 7.6e-05 | 450 | 5.3e-04 |
| 2 | 81, 81 | 8.0e-05 | 450 | not measured |
| 2 | 57, 95 | 3.3e-05 | 464 | not measured |
| 2 | 33, 99 | 3.2e-04 | 453 | not measured |
| 3 | 81, 81, 81 | 4.2e-05 | 450 | not measured |
| 3 | 57, 73, 95 | 2.0e-05 | 413 | not measured |
| 3 | 35, 59, 105 | 1.0e-04 | 396 | not measured |
| **4** (chosen) | 81, 81, 81, 81 | 2.2e-06 | 450 | 5.5e-04 |
| 4 | 59, 69, 83, 99 | 4.3e-06 | 434 | not measured |
| 4 | 37, 53, 75, 111 | 3.9e-05 | 390 | not measured |
<!-- end search -->

- **Four groups of rank 81 were chosen.** The score is about 35 times lower than that of version 1.0.0, at the same work.
- **Different ranks did not win.** Fewer modes for smooth fields pay for more modes at the fronts, but the typical run then loses more in the smooth part than it gains.
- **At low viscosity the winner is not better than one basis.** Its score there is slightly worse. By the rules this did not change the choice, because version 1.0.0 was far behind on all viscosities.

### Test

Median and largest error over the 128 runs of each new test split. The last two columns count the runs in which the separate bases have the lower error.

<!-- begin test -->
| Task | Error | Version 1.0.0 | Separate bases | One Fourier basis | 96 points | 192 points | Separate bases better than version 1.0.0 | Better than Fourier |
|---|---|---|---|---|---|---|---|---|
| Unseen field and viscosity | Relative L2 | 7.6e-05 / 8.1e-03 | 2.8e-06 / 8.0e-03 | 1.1e-06 / 7.4e-03 | 1.8e-05 / 1.8e-02 | 1.5e-07 / 9.4e-04 | 107 of 128 | 9 of 128 |
| Unseen field and viscosity | Energy | 1.3e-07 / 4.2e-05 | 1.0e-09 / 5.1e-05 | 7.7e-10 / 8.6e-05 | 1.5e-08 / 3.9e-04 | 1.2e-08 / 2.2e-06 | 82 of 128 | 43 of 128 |
| Unseen field and viscosity | Largest slope | 7.9e-04 / 6.6e-02 | 3.6e-05 / 6.5e-02 | 2.0e-05 / 5.2e-02 | 2.6e-04 / 1.0e-01 | 7.0e-07 / 9.9e-03 | 119 of 128 | 15 of 128 |
| Unseen field and viscosity | Front position | 9.4e-04 / 3.2e-03 | 2.6e-05 / 3.1e-03 | 1.7e-06 / 3.6e-04 | 1.8e-05 / 7.5e-04 | 2.7e-07 / 6.1e-05 | 125 of 128 | 0 of 128 |
| Viscosity below the training range | Relative L2 | 9.9e-03 / 5.0e-02 | 9.8e-03 / 5.0e-02 | 8.3e-03 / 4.5e-02 | 1.9e-02 / 7.8e-02 | 1.1e-03 / 1.3e-02 | 79 of 128 | 43 of 128 |
| Viscosity below the training range | Energy | 7.7e-05 / 1.5e-03 | 7.8e-05 / 1.5e-03 | 6.0e-05 / 1.7e-03 | 2.8e-04 / 5.5e-03 | 1.3e-06 / 1.9e-04 | 61 of 128 | 44 of 128 |
| Viscosity below the training range | Largest slope | 8.0e-02 / 2.8e-01 | 7.9e-02 / 2.8e-01 | 7.4e-02 / 2.4e-01 | 1.3e-01 / 3.2e-01 | 1.6e-02 / 1.1e-01 | 96 of 128 | 56 of 128 |
| Viscosity below the training range | Front position | 1.9e-03 / 5.7e-03 | 1.7e-03 / 5.2e-03 | 2.2e-04 / 7.1e-04 | 4.6e-04 / 5.3e-03 | 4.4e-05 / 1.9e-04 | 111 of 128 | 0 of 128 |
| Time beyond training | Relative L2 | 3.9e-05 / 7.3e-03 | 4.7e-07 / 7.2e-03 | 3.3e-08 / 5.2e-03 | 1.3e-06 / 1.4e-02 | 2.1e-08 / 4.6e-04 | 105 of 128 | 1 of 128 |
| Time beyond training | Energy | 2.2e-07 / 2.4e-05 | 1.1e-09 / 6.9e-05 | 5.8e-10 / 4.5e-05 | 1.2e-08 / 2.7e-04 | 8.1e-09 / 9.0e-07 | 80 of 128 | 42 of 128 |
| Time beyond training | Largest slope | 5.9e-04 / 6.0e-02 | 3.0e-06 / 5.9e-02 | 6.5e-07 / 4.4e-02 | 2.0e-05 / 9.3e-02 | 7.6e-08 / 6.0e-03 | 111 of 128 | 12 of 128 |
| Time beyond training | Front position | 1.0e-03 / 6.6e-03 | 3.2e-06 / 4.8e-03 | 6.0e-08 / 1.6e-04 | 1.3e-06 / 6.3e-04 | 1.7e-08 / 6.5e-06 | 108 of 128 | 0 of 128 |
| Both | Relative L2 | 6.6e-03 / 4.9e-02 | 6.6e-03 / 4.9e-02 | 5.9e-03 / 4.3e-02 | 1.4e-02 / 7.5e-02 | 5.6e-04 / 1.2e-02 | 51 of 128 | 35 of 128 |
| Both | Energy | 5.8e-05 / 8.6e-04 | 5.9e-05 / 9.0e-04 | 3.9e-05 / 9.8e-04 | 1.4e-04 / 4.2e-03 | 1.4e-06 / 1.0e-04 | 42 of 128 | 23 of 128 |
| Both | Largest slope | 6.0e-02 / 2.9e-01 | 6.0e-02 / 2.9e-01 | 5.3e-02 / 2.6e-01 | 1.1e-01 / 3.5e-01 | 7.6e-03 / 1.1e-01 | 71 of 128 | 45 of 128 |
| Both | Front position | 1.9e-03 / 1.8e-02 | 1.9e-03 / 1.8e-02 | 7.8e-05 / 2.7e-03 | 2.5e-04 / 8.2e-03 | 1.1e-05 / 2.5e-04 | 27 of 128 | 0 of 128 |
<!-- end test -->

The two controls agree to rounding, since all groups have the same rank and therefore the same Fourier modes. They share one column.

- **Inside the training range the typical error falls strongly,** in relative L2 norm by a factor of about 27 on [0, T] and more after T. Most runs improve. The largest error stays the same, because the steepest fronts still need more than 81 modes. The largest energy error after T is even about three times higher.
- **Below the training range almost nothing is gained.** The medians hardly move. On [0, T] slopes and front positions improve in most runs, but only slightly. After T fewer than half of the runs have a lower relative L2 error.
- **Fourier modes have the lower relative L2 error in nearly every run inside the training range,** and in most runs below it. The separate bases mainly repair a weakness of the single basis. That basis is shaped by the steepest snapshots, which hold most of the squared error, and it represents smooth fields worse than sines and cosines do. Splitting the snapshots removes most of this, but not all.
- **The solver with 192 points still has the lower relative L2 error everywhere,** both median and maximum. The separate bases are now ahead of the solver with 96 points in this error on all tasks. Their typical energy error inside the training range is also below that of the solver with 192 points, although the largest is not.

A Galerkin model on 81 Fourier modes solves the same equations as the full solver on a grid of 122 points, and with the same time step both agree to rounding. It needs no training data, and the solver evaluates the quadratic term with fast transforms instead of a matrix. For this problem, the best basis found therefore leads back to the coarse solver.

### Use of the groups and cost

Share of the saved times in each group, from smooth to steep:

<!-- begin use -->
| Viscosity | Group 1 | Group 2 | Group 3 | Group 4 | Switches per run | Operations (millions) |
|---|---|---|---|---|---|---|
| Interpolation | 33% | 23% | 22% | 22% | 2.9 | 900 |
| Extrapolation | 1% | 3% | 5% | 91% | 1.9 | 900 |
<!-- end use -->

Below the training range the model stays in the steepest group almost all the time. It then has a single basis again, which explains why so little is gained there.

<!-- begin time -->
| Method | Time per run (ms) |
|---|---|
| POD-Galerkin, version 1.0.0 | 58.2 to 66.4 |
| POD-Galerkin, separate bases | 58.6 to 69.5 |
| 96 points | 1.9 to 2.7 |
| 192 points | 2.8 to 4.0 |
<!-- end time -->

Times are ranges over five hosted machines, one thread, measured as in [cost.md](cost.md) but in a separate series ([results/cost_local_bases/](../results/cost_local_bases)). The checks and transfers add almost no operations, and a run takes 1 to 8 percent longer than with one basis. The solver with 192 points is 16 to 25 times faster than the separate bases. The model has to store four sets of operators instead of one.

## What this does not show

- Only one way of grouping was tried. Groups by viscosity or by similarity of the snapshots could behave differently.
- The bases cannot follow a moving front. Shifted modes are a different idea and were not tested.
- In a flow with a fixed geometry, POD modes can be far better than Fourier modes ([pod.md](pod.md)). Separate bases could then be worth more than here.
