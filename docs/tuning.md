# Tuning protocol

This protocol was written before any surrogate was fitted. [tuning.py](../python/rom_benchmark/tuning.py) enforces the budget and records every configuration tried, including the ones that failed.

## Rules for every method

- **Budget:** 20 configurations.
- **Data:** models are fitted on `train` and scored on `validation`, both on [0, T] only. No test split and nothing from (T, 2T] is used.
- **Score:** the relative L2 error averaged over the scored times, then the median over the validation runs. A configuration for which more than half of the runs break counts as failed.
- **Choice:** the lowest score wins. One configuration is chosen per method and used for every test. It is not chosen again for each task.
- **After the choice:** the test splits are evaluated once with the chosen configuration. If a mistake in the code forces a second evaluation, the reason is written down with the results.

## What each method may tune

| Method | Tuned | Fixed in advance |
|---|---|---|
| POD-Galerkin | Rank, and the strength of a stabilization if one is used | L2 inner product, no subtraction of a mean field |
| DMD | Rank | Exact DMD on snapshots of the velocity |
| FNO | Width, modes, layers, learning rate and training length | Inputs, loss and one-step prediction |

## Where the comparison is not equal

- **DMD sees different data.** DMD fits one linear model to one run. It cannot use the training split for an unseen field. For time extrapolation it is fitted to [0, T] of the very run it then continues, which the other methods never see: they start from the initial field alone. For the same reason its score comes from fitting the first half of [0, T] of each validation run and predicting the second half.
- **Equal counts are not equal compute.** Twenty FNO trainings cost far more than twenty POD ranks. The time spent on tuning is recorded and reported for each method.
- **The FNO depends on its random seed.** Tuning uses one seed per configuration. The chosen configuration is then trained with at least five new seeds, and all of them are reported.

## Plots against rank

Plots of error against rank show test errors for many ranks. They describe how the methods behave and play no part in the choice. The tuned rank is marked in them.

## Models improved after the first test

The ideas for improving the models come from their errors on the first two test splits. Results of improved models on those splits would be too good, even if every setting were tuned on validation data. These rules were written before the new test splits were generated.

- **New test splits.** Improved models are measured on `new_test_interpolation` and `new_test_extrapolation`, once each, after all choices are made. The first two test splits are not used for them.
- **Reference.** The models of version 1.0.0 are measured on the new splits first, unchanged. The claims checked again are listed in [retest.py](../python/rom_benchmark/retest.py). A claim that does not hold on the new splits is reported as such.
- **Budget.** An improved method again has 20 configurations, shared by all changes to it.
- **No data below the training range.** Viscosities below 0.02 are used neither for fitting nor for any choice, also not from new runs. Otherwise the test below the range would no longer be extrapolation.
- **Substitute for tuning extrapolation.** A change meant to help at low viscosity may be judged inside the training range: fit on the training runs with a viscosity of at least 0.04 and score on the validation runs below 0.04, together with the training runs below 0.04 that were left out of the fit. The last part was added before the first such trial, because only 8 validation runs lie below 0.04. The chosen setting is then fitted to all training runs. Trials of this kind count towards the budget.

The search for a better FNO has its own page, [improved_fno.md](improved_fno.md), and so do separate bases for POD-Galerkin, [local_bases.md](local_bases.md), and a learned correction for the coarse solver, [learned_correction.md](learned_correction.md).
