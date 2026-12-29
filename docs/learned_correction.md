# A learned correction for the coarse solver

The solver with 96 points is the fastest method here, but its grid holds only 31 wavenumbers, too few for steep fronts ([coarse_solver.md](coarse_solver.md)). A small learned term is added to it. It is only useful if it beats finer grids of the plain solver at equal cost, so it is compared with up to 192 points and not only with 96. It lowers the errors of the 96 points a lot, but a plain solver with 160 or 192 points is the better choice on every task, although the rules below call the correction useful on one of them ([result](#result)). The rules were written before the first trial. They add to those in [tuning.md](tuning.md#models-improved-after-the-first-test).

## What was known before

Some checks on training runs alone came before these rules. They used no validation or test data. Where something was fitted, one half of the training runs was used for the fit and the other half for the check.

- **A correction of the 31 wavenumbers alone would gain almost nothing.** Cutting the exact solution to them gives nearly the same error as the solver itself. The model must also predict wavenumbers above 31.
- **A product of two filtered fields predicts them well.** It removed about 98 percent of the missing part for the typical run. A pointwise network of the same cost removed about 70 percent, and a cubic term improved the product further.
- **There is a reason for this.** By the Cole-Hopf transform, every singularity of the solution in the complex plane is a simple pole of the same strength, proportional to the viscosity. If one pole dominates, the coefficient of wavenumber a + b is the product of those of a and b, divided by 2 i nu. This gives a formula without any training. It is a control below.
- **The missing wavenumbers must also act on the solver.** Added to the output alone, the formula leaves the error of the lower wavenumbers, which is then the larger part.
- **The solver with 192 points stayed far ahead** at low viscosity in all these checks. The solver with 144 points did not.

The step size, the number of steps and the loss below were also set in these checks.

## The model

- **High wavenumbers.** The field without its mean is multiplied by two learned filters. The product of the two results on a grid of 128 points, multiplied by a third filter, gives wavenumbers 32 to 62.
- **Effect on the solver.** These wavenumbers and the kept ones give the part of the nonlinear term that the coarse grid misses. It is computed on the same grid, multiplied by the time step and a fourth learned filter, and added to the state once per step. Output is taken after half of this addition, which makes the splitting symmetric.
- **What holds by construction.** The mean is conserved. A shift of the field shifts the prediction, exactly for multiples of the spacing of the 128 points. For other shifts there is a small aliasing error from the square of the added wavenumbers. A grid of 160 points would remove it, but gave the same errors to two digits in the checks above.
- **Viscosity.** Either the filters depend on it through a small network, evaluated once per run, or the field is divided by it. The second choice follows from the equation, because the field divided by the viscosity obeys an equation without parameters. The fourth filter always depends on the viscosity.

## Limit on the work

One step may cost at most as many operations as one step of the solver with 192 points. The solver with 96 points leaves 16 483 operations for the correction, counted as in [operations.md](operations.md). Pointwise products and activations are counted here as well, since they are a visible part of so small a model.

## Trials

The budget is 20 configurations. At most 15 are used. Every trial has the seed of the first tuning.

1. **High wavenumbers alone (6).** The product, the product with a cubic term, and a pointwise network, each with both treatments of the viscosity. They are fitted to the exact fields of the training runs, with exact lower wavenumbers as input.
2. **Inside the solver (6).** The product with both treatments of the viscosity, trained over 1, 4 or 16 steps of the solver. The other two forms do not fit into the limit together with their effect on the solver.
3. **Low viscosity (up to 3).** The best configurations of round 2 that are within 20 percent of the lowest score, fitted again to the training runs with a viscosity of at least 0.04. They are scored on the 8 validation runs and 64 training runs below 0.04.

**Stopping rule.** Round 1 is scored with exact lower wavenumbers, which is an advantage no real prediction has. If the median error of every form over the 8 validation runs below 0.04 is still higher than that of the solver with 128 points, rounds 2 and 3 are skipped. The best form of round 1 is then added to the output of the solver with 96 points and tested like that.

## Training

Adam with a rate of 0.01 that falls to zero, 6000 steps with 256 fields each in round 1, and 4000 steps with 128 starting fields each in rounds 2 and 3. The loss is the error divided by the size of the exact wavenumbers above 31, averaged over the fields. Smooth and steep fields then count alike. A ten-millionth of the size of the field is added to the divisor. This is about the error of the time step, and without it the smoothest fields would dominate the loss. All computations use double precision, because the errors reached are below what single precision can hold.

## Choice

The score is that of the first tuning, on the 32 validation runs over (0, T]. Among the configurations of round 3, the one with the lowest score at low viscosity is chosen.

## Controls

They cannot be chosen, and they do not count as trials because nothing is decided with them.

- **The formula without training,** with the same effect on the solver. The weights of its inputs were set on training runs. If it is as good, learning adds nothing.
- **The plain solver** with 96, 128, 144, 160 and 192 points, one step per saved time.

## Test

The chosen configuration is trained on all training runs with five seeds that were not used before, 2037 to 2041. It is measured once on the two new test splits, next to all controls. All tasks and errors are reported.

- **Accuracy.** For each task and error, the medians over the runs are averaged over the seeds. A difference counts only if it is larger than two standard deviations over the seeds. The largest errors are reported next to them.
- **Cost.** The correction is part of the C++ solver and is timed on the machines of [cost.md](cost.md), with one thread. All methods are timed in turn, many times, because the differences between them are small. The filters are computed before the run and are not part of the time.
- **Useful or not.** The correction is useful for a task if no plain solver from the list is at least as fast and also at least as accurate in the median relative L2 error. A plain solver counts as at least as fast if its median time is not longer on at least three of the five machines. It counts as at least as accurate unless the correction is better by more than two standard deviations over the seeds. These two definitions were added after the search, before the final training and the test.

## Result

### Search

Fifteen of the 20 configurations were used, and none failed. In round 1 the predicted wavenumbers were added to the output of the solver with 96 points. For the last column, the exact lower wavenumbers took the place of the solver, as in the stopping rule.

<!-- begin round one -->
| Form | Score, all viscosities | Exact lower wavenumbers, below 0.04 |
|---|---|---|
| Product, divided by viscosity | 4.2e-06 | 1.2e-04 |
| Product, filters depend on viscosity | 4.2e-06 | 1.2e-04 |
| Cubic, divided by viscosity | 4.2e-06 | 6.6e-05 |
| Cubic, filters depend on viscosity | 4.2e-06 | 6.6e-05 |
| Pointwise, divided by viscosity | 7.9e-06 | 7.7e-04 |
| Pointwise, filters depend on viscosity | 7.9e-06 | 7.9e-04 |
<!-- end round one -->

The solver with 128 points has an error of 7.5e-04 on the same 8 runs, so the stopping rule did not apply. The cubic form is the most accurate with exact input, but does not fit into the work limit together with its effect on the solver.

Rounds 2 and 3, next to the controls:

<!-- begin search -->
| Model | Score, all viscosities | Score, low viscosity |
|---|---|---|
| 96 points | 2.4e-05 | 2.2e-03 |
| 128 points | 1.0e-06 | 3.7e-04 |
| 144 points | 3.3e-07 | 1.6e-04 |
| 160 points | 1.8e-07 | 6.2e-05 |
| 192 points | 1.8e-07 | 1.3e-05 |
| Formula, no training | 1.1e-06 | 1.1e-04 |
| Product, divided by viscosity, 1 step | 5.2e-07 | not measured |
| Product, divided by viscosity, 4 steps | 5.1e-07 | not measured |
| **Product, divided by viscosity, 16 steps** (chosen) | 4.8e-07 | 9.2e-05 |
| Product, filters depend on viscosity, 1 step | 4.9e-07 | not measured |
| Product, filters depend on viscosity, 4 steps | 4.5e-07 | 1.5e-04 |
| Product, filters depend on viscosity, 16 steps | 4.6e-07 | 1.4e-04 |
<!-- end search -->

- **The six configurations of round 2 are close together.** The best three went on to round 3, and there the field divided by the viscosity, trained over 16 steps, had the lowest score.
- **The solver with 160 points already had the lower score in both columns** before the test.

### Test

Median and largest error over the 128 runs of each new test split. For the learned correction, the median is averaged over the five seeds and given with its standard deviation, and the largest error is that of all seeds. No run broke.

<!-- begin test -->
| Task | Error | 96 points | 128 points | 144 points | 160 points | 192 points | Formula | Learned |
|---|---|---|---|---|---|---|---|---|
| Unseen field and viscosity | Relative L2 | 1.8e-05 / 1.8e-02 | 6.5e-07 / 6.1e-03 | 2.1e-07 / 3.9e-03 | 1.5e-07 / 2.2e-03 | 1.5e-07 / 9.4e-04 | 6.5e-07 / 3.1e-03 | 3.7e-07 ± 2e-09 / 2.4e-03 |
| Unseen field and viscosity | Energy | 1.5e-08 / 3.9e-04 | 1.2e-08 / 6.2e-05 | 1.2e-08 / 2.8e-05 | 1.2e-08 / 1.0e-05 | 1.2e-08 / 2.2e-06 | 1.3e-08 / 5.0e-05 | 1.3e-08 ± 4e-10 / 4.0e-05 |
| Unseen field and viscosity | Largest slope | 2.6e-04 / 1.0e-01 | 1.1e-05 / 4.5e-02 | 2.3e-06 / 3.1e-02 | 7.6e-07 / 2.0e-02 | 7.0e-07 / 9.9e-03 | 4.1e-06 / 6.6e-03 | 3.7e-06 ± 1e-07 / 7.9e-03 |
| Unseen field and viscosity | Front position | 1.8e-05 / 7.5e-04 | 1.3e-06 / 3.0e-04 | 4.6e-07 / 2.0e-04 | 3.5e-07 / 1.3e-04 | 2.7e-07 / 6.1e-05 | 1.6e-06 / 4.6e-04 | 1.2e-06 ± 3e-08 / 4.4e-04 |
| Viscosity below the training range | Relative L2 | 1.9e-02 / 7.8e-02 | 6.8e-03 / 4.0e-02 | 4.3e-03 / 3.0e-02 | 2.6e-03 / 2.2e-02 | 1.1e-03 / 1.3e-02 | 4.6e-03 / 3.9e-02 | 3.5e-03 ± 3e-05 / 3.0e-02 |
| Viscosity below the training range | Energy | 2.8e-04 / 5.5e-03 | 4.4e-05 / 1.4e-03 | 2.1e-05 / 8.1e-04 | 8.0e-06 / 4.5e-04 | 1.3e-06 / 1.9e-04 | 3.4e-05 / 1.7e-03 | 3.5e-05 ± 3e-06 / 1.6e-03 |
| Viscosity below the training range | Largest slope | 1.3e-01 / 3.2e-01 | 6.5e-02 / 2.2e-01 | 4.7e-02 / 1.9e-01 | 3.1e-02 / 1.5e-01 | 1.6e-02 / 1.1e-01 | 1.4e-02 / 1.1e-01 | 1.4e-02 ± 2e-04 / 1.1e-01 |
| Viscosity below the training range | Front position | 4.6e-04 / 5.3e-03 | 1.9e-04 / 6.1e-04 | 1.3e-04 / 4.4e-04 | 8.3e-05 / 3.1e-04 | 4.4e-05 / 1.9e-04 | 2.8e-04 / 1.8e-03 | 2.9e-04 ± 4e-06 / 1.6e-03 |
| Time beyond training | Relative L2 | 1.3e-06 / 1.4e-02 | 3.0e-08 / 4.2e-03 | 2.4e-08 / 2.5e-03 | 2.2e-08 / 1.3e-03 | 2.1e-08 / 4.6e-04 | 3.0e-08 / 1.2e-03 | 2.5e-08 ± 4e-11 / 8.1e-04 |
| Time beyond training | Energy | 1.2e-08 / 2.7e-04 | 8.1e-09 / 3.3e-05 | 8.1e-09 / 1.3e-05 | 8.1e-09 / 4.8e-06 | 8.1e-09 / 9.0e-07 | 8.1e-09 / 2.0e-05 | 9.7e-09 ± 3e-10 / 2.1e-05 |
| Time beyond training | Largest slope | 2.0e-05 / 9.3e-02 | 2.4e-07 / 3.7e-02 | 1.3e-07 / 2.4e-02 | 8.7e-08 / 1.4e-02 | 7.6e-08 / 6.0e-03 | 1.5e-07 / 2.9e-03 | 1.1e-07 ± 4e-09 / 4.7e-03 |
| Time beyond training | Front position | 1.3e-06 / 6.3e-04 | 4.1e-08 / 1.2e-04 | 2.2e-08 / 6.0e-05 | 2.1e-08 / 2.5e-05 | 1.7e-08 / 6.5e-06 | 5.3e-08 / 5.3e-04 | 3.7e-08 ± 4e-09 / 4.3e-04 |
| Both | Relative L2 | 1.4e-02 / 7.5e-02 | 4.8e-03 / 3.9e-02 | 2.9e-03 / 2.9e-02 | 1.5e-03 / 2.1e-02 | 5.6e-04 / 1.2e-02 | 2.0e-03 / 3.1e-02 | 1.4e-03 ± 9e-06 / 2.3e-02 |
| Both | Energy | 1.4e-04 / 4.2e-03 | 2.7e-05 / 8.4e-04 | 1.3e-05 / 4.9e-04 | 5.4e-06 / 2.8e-04 | 1.4e-06 / 1.0e-04 | 1.8e-05 / 8.1e-04 | 8.5e-05 ± 3e-06 / 1.8e-03 |
| Both | Largest slope | 1.1e-01 / 3.5e-01 | 4.5e-02 / 2.4e-01 | 3.0e-02 / 2.0e-01 | 1.8e-02 / 1.6e-01 | 7.6e-03 / 1.1e-01 | 6.6e-03 / 1.0e-01 | 7.7e-03 ± 2e-04 / 1.0e-01 |
| Both | Front position | 2.5e-04 / 8.2e-03 | 6.6e-05 / 2.6e-03 | 4.2e-05 / 2.3e-03 | 2.6e-05 / 5.0e-04 | 1.1e-05 / 2.5e-04 | 1.1e-04 / 4.9e-03 | 1.1e-04 ± 3e-06 / 2.9e-03 |
<!-- end test -->

What the learned correction is, compared with each control:

<!-- begin verdict -->
| Task | Error | Against 96 points | Against 128 points | Against 144 points | Against 160 points | Against 192 points | Against the formula |
|---|---|---|---|---|---|---|---|
| Unseen field and viscosity | Relative L2 | better | better | worse | worse | worse | better |
| Unseen field and viscosity | Energy | better | worse | worse | worse | worse | no clear difference |
| Unseen field and viscosity | Largest slope | better | better | worse | worse | worse | better |
| Unseen field and viscosity | Front position | better | no clear difference | worse | worse | worse | better |
| Viscosity below the training range | Relative L2 | better | better | better | worse | worse | better |
| Viscosity below the training range | Energy | better | better | worse | worse | worse | no clear difference |
| Viscosity below the training range | Largest slope | better | better | better | better | better | worse |
| Viscosity below the training range | Front position | better | worse | worse | worse | worse | worse |
| Time beyond training | Relative L2 | better | better | worse | worse | worse | better |
| Time beyond training | Energy | better | worse | worse | worse | worse | worse |
| Time beyond training | Largest slope | better | better | better | worse | worse | better |
| Time beyond training | Front position | better | no clear difference | worse | worse | worse | better |
| Both | Relative L2 | better | better | better | better | worse | better |
| Both | Energy | better | worse | worse | worse | worse | worse |
| Both | Largest slope | better | better | better | better | no clear difference | worse |
| Both | Front position | better | worse | worse | worse | worse | no clear difference |
<!-- end verdict -->

- **The error of the solver with 96 points falls strongly,** in relative L2 norm by a factor of about 5 to 50, depending on the task. The correction is also ahead of 128 points in this error everywhere.
- **The solver with 192 points has the lower relative L2 error on every task,** below the training range by a factor of 2.5 to 3. The solver with 160 points is ahead on three tasks. On the fourth, low viscosity at later times, the correction is 7 percent better in the median, but its largest error is higher.
- **Learning adds something to the formula, but not much.** The relative L2 error is lower by a factor of 1.2 to 1.8. Several other errors do not improve. The energy error at low viscosity and later times is even about five times larger than with the formula.
- **Slopes gain the most.** Below the training range the largest slope is about as accurate as with 192 points, because the added wavenumbers sharpen the fronts.
- **Front positions gain little.** Below the training range the solver with 128 points already places the fronts better.

### Cost and use

<!-- begin time -->
| Method | Time per run (ms) | Time relative to the learned correction | Machines on which it is at least as fast | Operations (millions) |
|---|---|---|---|---|
| 96 points | 1.66 to 2.73 | 0.67 to 0.69 | 5 of 5 | 7.7 |
| 128 points | 2.01 to 3.26 | 0.80 to 0.83 | 5 of 5 | 8.7 |
| 144 points | 2.09 to 3.49 | 0.85 to 0.88 | 5 of 5 | 9.3 |
| 160 points | 2.07 to 3.43 | 0.85 to 0.87 | 5 of 5 | 9.8 |
| 192 points | 2.48 to 4.03 | 0.99 to 1.03 | 1 of 5 | 11.0 |
| Formula | 2.30 to 3.82 | 0.95 to 0.96 | 5 of 5 | 10.3 |
| Learned correction | 2.42 to 4.00 | 1 |  | 10.8 |
<!-- end time -->

Times are ranges over five hosted machines, one thread, measured in a separate series ([results/cost_learned_correction/](../results/cost_learned_correction)). Each median comes from 300 runs, taken in turns with the other methods. The network that gives the filters is not included. It needs about 12 000 operations once per run, less than one percent of the correction.

By the rule above:

<!-- begin use -->
| Task | Plain solvers at least as fast and as accurate | Useful |
|---|---|---|
| Unseen field and viscosity | 144 points, 160 points | no |
| Viscosity below the training range | 160 points | no |
| Time beyond training | 144 points, 160 points | no |
| Both | none | yes |
<!-- end use -->

**The one yes is a narrow one and should not be read as a recommendation.** The solver with 192 points is 2.5 times more accurate on that task. It is excluded only because it was slower on four of the five machines, by at most 3 percent. The rule looks at the order of the times and not at the size of the difference. The solver with 160 points is excluded because its error is 7 percent higher, while it takes about 14 percent less time. A user would choose one of these two on every task.

A finer grid is hard to beat here because it is so cheap. The solver with 192 points has twice the points of the coarse one and takes only about 1.5 times as long, since much of the work is the transform of every saved field to the output grid. The correction needs that whole difference to approach what the finer grid computes without any training.

## What this does not show

- **The product form is specific to this equation.** It rests on the poles that follow from the Cole-Hopf transform. That transform also solves the Burgers equation exactly, so for this equation nobody needs the correction. Other equations need another form.
- **In two or three dimensions the balance could change.** There a finer grid costs much more, also because the time step often has to shrink with it. This was not tested.
- **Only small models were tried,** within the work limit. A larger one would be slower than the solver with 192 points.
- **The small differences in time depend on the program.** The transforms are those of Eigen. Another library or processor could change the order of the correction and the solver with 192 points.
