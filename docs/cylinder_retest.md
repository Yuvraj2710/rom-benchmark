# The cylinder results on new test runs

The results for the cylinder flow in version 1.2.0 come from one use of two test splits with 32 runs each ([cylinder_comparison.md](cylinder_comparison.md)). Some statements were formed by looking at those runs, above all the explanation of the worst ones. This page checks the main statements on new runs, as [retest.md](retest.md) does for the Burgers equation.

## Rules

These rules and the claims below were written down before the new runs were generated.

- **New runs.** 64 runs for each range of the Reynolds number, twice as many as before, with start fields from a random stream that no other dataset uses. Each Reynolds number lies a quarter into its interval. The midpoints would be those of the training runs.
- **Same models.** POD-Galerkin, DMD, the five trained networks and the matched solver of version 1.2.0. Nothing is fitted to new data or tuned again.
- **One use.** The new splits are measured once. Every claim is reported, whether it holds or not.
- **Claims.** Each one is computed by [cylinder_retest.py](../python/rom_benchmark/cylinder_retest.py) from a results file, in the same way for the first and the new runs. A typical error is a median over runs, for the FNO averaged over the seeds. Where two methods are ranked, except against the solver, the lead must exceed two standard deviations over the FNO seeds.
- **Times are not checked.** They do not depend on the test runs, and neither does the choice of the matched solver, which used validation data.

## Claims

<!-- begin claims -->
| Claim | First test runs | New test runs |
|---|---|---|
| Inside the training range, the typical velocity errors of POD-Galerkin and the FNO are at most 5 percent of the fluctuations, rounded to whole percent | holds | not measured yet |
| The matched solver has a lower median and maximum than POD-Galerkin and the FNO, for every error, inside and above the range | holds | not measured yet |
| Inside the range, POD-Galerkin has the lower typical velocity error up to T and the FNO after it | holds | not measured yet |
| Inside the range, POD-Galerkin has the lower typical errors of mean drag and lift | holds | not measured yet |
| Above the range on (T, 2T], the typical velocity errors of both are more than ten times those inside | holds | not measured yet |
| Above the range on (T, 2T], POD-Galerkin is typically worse than the mean flow and the FNO is not | holds | not measured yet |
| Above the range, the FNO has the better shedding frequency and the worse lift | holds | not measured yet |
| Above the range, the typical velocity error of the projection is less than a fifth of that of POD-Galerkin | holds | not measured yet |
| DMD, which has seen the run up to T, has the lowest typical velocity error of the three after it | holds | not measured yet |
| No prediction of the three methods blows up | holds | not measured yet |
| In every seed, the largest lift error of the FNO inside the range is at Re below 70 | holds | not measured yet |
| The error of DMD rises with the change of the Reynolds number at the start: rank correlation above 0.5 inside and above the range | holds | not measured yet |
| Inside the range, the same holds on [0, T] for the FNO and not for POD-Galerkin | holds | not measured yet |
<!-- end claims -->

The last three claims need this check most. They describe single runs or correlations that were found after the first test.
