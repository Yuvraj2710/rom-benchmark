# Search for a better FNO

Three changes to the FNO are tried: several saved times per call, conserving the mean with an energy term in the loss, and training on rollouts ([fno.md](fno.md)). The configuration chosen from them is not clearly better overall ([result](#result)). The rules below were written before the first training of this search, with one later addition that is marked. They add to those in [tuning.md](tuning.md#models-improved-after-the-first-test).

## What stays fixed

Width, modes, layers, learning rate and the number of optimizer steps are those of version 1.0.0. Every configuration is trained once, with the seed of the first tuning. No test split is used.

## Rounds

The changes share one budget of 20 configurations. The rounds use at most 18.

1. **Single changes (8).** Conserving the mean alone, and then together with one of these: 2, 4 or 8 saved times per call, an energy weight of 1 or 10, or 2 or 4 calls per training example. Conserving the mean is included everywhere because the exact solution does it and it costs almost nothing.
2. **Combinations (up to 4).** The best value of each of the three other changes is taken, and all pairs and the triple are trained. A change whose best value scores more than 20 percent worse than conserving the mean alone is left out.
3. **Low viscosity (up to 6).** The configuration of version 1.0.0 and the five best others are trained again on the training runs with a viscosity of at least 0.04 and scored below 0.04. Only configurations within 20 percent of the lowest score so far take part. Version 1.0.0 always does, as a reference.

The other two configurations are used only if a mistake in the code forces a repetition. The reason is then written down here. A training that breaks down counts as a failed configuration and is not repeated.

The energy weights were set by size: in the published networks the energy error is about half of the relative L2 error on validation data. A weight of 1 makes the two terms comparable, a weight of 10 lets the energy dominate.

## Scores

- **All viscosities.** Fitted to all 256 training runs, scored on the 32 validation runs over (0, T]. This is the score of the first tuning, so the published configuration has one already and is not trained again for it.
- **Low viscosity.** Fitted to 192 runs, scored on the 8 validation runs and the 64 training runs below 0.04, which this training has not seen. Eight runs alone would be too few. The number of epochs is the same, so these trainings take three quarters of the steps. This holds for all of them.
- **Energy.** The energy error is reported for every configuration. It decides nothing.

## Choice

Among the configurations of round 3 that are within 20 percent of the lowest score on all viscosities, the one with the lowest score at low viscosity is chosen. The published configuration can win.

The 20 percent stand for the effect of the seed. The published configuration, trained with several seeds, varies by up to 16 percent on this score.

## After the choice

The chosen configuration is trained on all training runs with five seeds that were not used before, 2032 to 2036. It is then measured once on the two new test splits and compared with version 1.0.0, also if it is not better. If the published configuration wins, there is nothing new to test, and the result is that none of the changes helped.

The search left one thing open: when a difference in this last test counts. The following was added after the search and before the first of the five trainings. For each task and error, the medians over the runs are averaged over the seeds. One model is called better only if its average is lower by more than two standard deviations over the seeds of either model, as in [comparison.md](comparison.md). All tasks and errors are reported, not only those with a clear result.

## What this search cannot show

- One seed per configuration cannot separate small differences. The rule for ties limits the damage but does not remove it.
- The check at low viscosity goes from 0.04 down to 0.02. The test goes from 0.02 down to 0.01. A configuration that is good at the first need not be good at the second.
- Width, depth and learning rate were chosen for the unchanged network. The changes might do better with other values.

## Result

### Search

The search used 15 of the 20 configurations. No training failed or was repeated. The scores are relative L2 errors on validation data, from one seed per configuration.

<!-- begin search -->
| Configuration | Score, all viscosities | Energy error, all viscosities | Score, low viscosity | Energy error, low viscosity |
|---|---|---|---|---|
| Version 1.0.0 | 3.03e-04 | not measured | 4.14e-03 | 1.05e-03 |
| **Mean conserved** (chosen) | 3.08e-04 | 1.66e-04 | 3.68e-03 | 1.27e-03 |
| Mean conserved, 2 saved times per call | 3.06e-04 | 1.56e-04 | 3.95e-03 | 1.51e-03 |
| Mean conserved, 4 saved times per call | 3.35e-04 | 1.92e-04 | not measured | not measured |
| Mean conserved, 8 saved times per call | 4.46e-04 | 2.26e-04 | not measured | not measured |
| Mean conserved, energy weight 1 | 3.75e-04 | 1.84e-04 | not measured | not measured |
| Mean conserved, energy weight 10 | 1.49e-03 | 5.12e-04 | not measured | not measured |
| Mean conserved, rollouts of 2 calls | 2.69e-04 | 1.14e-04 | 3.95e-03 | 1.65e-03 |
| Mean conserved, rollouts of 4 calls | 3.00e-04 | 1.50e-04 | 3.77e-03 | 1.56e-03 |
| Mean conserved, 2 saved times per call, rollouts of 2 calls | 2.81e-04 | 1.26e-04 | 4.07e-03 | 1.06e-03 |
<!-- end search -->

- **The energy term was left out of the combinations.** Its better weight scored 22 percent worse than conserving the mean alone, just beyond the limit of 20 percent. It did not lower the energy error either.
- **Rollouts of two calls had the lowest score on all viscosities.** The lead over version 1.0.0 is within the 20 percent that count as a tie.
- **Two saved times per call cost no accuracy that this search could detect.** The network is then called half as often. Eight saved times were clearly worse.
- **Conserving the mean alone was chosen,** because it had the lowest score at low viscosity. The six scores there are close together, so the choice rests on small differences.

### Test

The chosen configuration, trained with five new seeds, against version 1.0.0 on the new test splits. Each cell gives the median over runs as mean and standard deviation over seeds, and then the worst run of any seed.

<!-- begin test -->
| Task | Error | Version 1.0.0 | Chosen FNO | Chosen FNO is |
|---|---|---|---|---|
| Unseen field and viscosity | Relative L2 | 2.8e-04 ± 1e-05 / 5.2e-03 | 2.5e-04 ± 2e-05 / 5.2e-03 | **better** |
| Unseen field and viscosity | Energy | 1.3e-04 ± 1e-05 / 1.0e-03 | 1.2e-04 ± 2e-05 / 1.0e-03 | no clear difference |
| Unseen field and viscosity | Largest slope | 3.6e-04 ± 2e-05 / 5.3e-02 | 3.4e-04 ± 2e-05 / 2.7e-02 | no clear difference |
| Unseen field and viscosity | Front position | 1.8e-04 ± 2e-05 / 8.5e-03 | 1.7e-04 ± 1e-05 / 5.8e-03 | no clear difference |
| Viscosity below the training range | Relative L2 | 7.6e-03 ± 9e-04 / 6.3e-02 | 7.1e-03 ± 6e-04 / 5.7e-02 | no clear difference |
| Viscosity below the training range | Energy | 1.6e-03 ± 2e-04 / 1.3e-02 | 1.8e-03 ± 4e-04 / 2.3e-02 | no clear difference |
| Viscosity below the training range | Largest slope | 5.0e-02 ± 3e-03 / 2.7e-01 | 4.9e-02 ± 4e-03 / 2.6e-01 | no clear difference |
| Viscosity below the training range | Front position | 1.9e-03 ± 2e-04 / 3.0e-02 | 1.7e-03 ± 3e-04 / 3.1e-02 | no clear difference |
| Time beyond training | Relative L2 | 3.5e-04 ± 3e-05 / 8.9e-03 | 3.0e-04 ± 2e-05 / 8.8e-03 | no clear difference |
| Time beyond training | Energy | 1.9e-04 ± 2e-05 / 2.7e-03 | 1.7e-04 ± 2e-05 / 2.3e-03 | no clear difference |
| Time beyond training | Largest slope | 4.1e-04 ± 6e-05 / 2.7e-01 | 4.2e-04 ± 3e-05 / 1.3e-01 | no clear difference |
| Time beyond training | Front position | 3.8e-04 ± 3e-05 / 3.7e-02 | 4.0e-04 ± 8e-05 / 3.6e-02 | no clear difference |
| Both | Relative L2 | 1.5e-02 ± 2e-03 / 1.1e-01 | 1.4e-02 ± 1e-03 / 1.3e-01 | no clear difference |
| Both | Energy | 2.3e-03 ± 2e-04 / 2.4e-02 | 3.0e-03 ± 3e-04 / 5.6e-02 | **worse** |
| Both | Largest slope | 4.7e-02 ± 3e-03 / 7.4e-01 | 4.7e-02 ± 7e-03 / 1.2e+00 | no clear difference |
| Both | Front position | 4.5e-03 ± 7e-04 / 5.6e-02 | 3.8e-03 ± 7e-04 / 5.9e-02 | no clear difference |
<!-- end test -->

**Conserving the mean does not make the FNO clearly better overall.** Of 16 comparisons, one is better, one is worse and 14 show no clear difference.

- **Better:** the relative L2 error for an unseen field and viscosity is about 13 percent lower. It is still more than three times that of POD-Galerkin and more than ten times that of the solver with 96 points on the same runs ([retest.md](retest.md)).
- **Worse:** the energy error below the training range and beyond the training time is about a third higher.
- **Low viscosity is not solved.** The lead at low viscosity that decided the choice did not become a clear difference in the test. The relative L2 error below the training range remains more than ten times larger than inside it.

The spread is estimated from five seeds, and 16 comparisons were made. A single one that passes the rule is weak evidence in either direction.

The FNO has now had two tuning budgets and POD-Galerkin one. This favours the FNO, but all claims in [retest.md](retest.md) hold with the chosen FNO as well. The surrogate with the lowest typical error stays the same for every task and error but one: for the largest slope below the training range and beyond the training time, the lead of the FNO is now within the spread over seeds. The tables on the other pages still show version 1.0.0.
