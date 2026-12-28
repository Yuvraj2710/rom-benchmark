# Search for a better FNO

Three changes to the FNO are tried: several saved times per call, conserving the mean with an energy term in the loss, and training on rollouts ([fno.md](fno.md)). The rules below were written before the first training of this search. They add to those in [tuning.md](tuning.md#models-improved-after-the-first-test).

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
