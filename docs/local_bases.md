# Separate POD bases for smooth and steep fields

The error of POD-Galerkin is almost entirely that of its basis ([failures.md](failures.md)), so only a better basis can lower it much. Here the training snapshots are divided into groups by steepness, each group gets its own basis, and the reduced model switches between them during a run. The rules below were written before the first trial. They add to those in [tuning.md](tuning.md#models-improved-after-the-first-test).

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
