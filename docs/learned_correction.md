# A learned correction for the coarse solver

The solver with 96 points is the fastest method here, but its grid holds only 31 wavenumbers, too few for steep fronts ([coarse_solver.md](coarse_solver.md)). A small learned term is added to it. It is only useful if it beats finer grids of the plain solver at equal cost, so it is compared with up to 192 points and not only with 96. The rules below were written before the first trial. They add to those in [tuning.md](tuning.md#models-improved-after-the-first-test).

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
- **Useful or not.** The correction is useful for a task if no plain solver from the list is at least as fast and also at least as accurate in the median relative L2 error. A plain solver counts as at least as fast if its median time is not longer on at least three of the five machines. It counts as at least as accurate unless the correction is better by more than two standard deviations over the seeds.
