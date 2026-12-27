# Coarse solver as a baseline

The reference solver keeps its error below 1e-6 ([datasets.md](datasets.md)). No surrogate here is that accurate, so a speedup over the reference solver compares a cheap inaccurate method with an expensive accurate one. The fair question is whether a surrogate is faster than the same solver on a grid that gives the same error.

## How it is measured

- **Configurations.** Nine grids from 64 to 1024 points, each with 1, 2, 4 and 10 time steps per saved time, 36 in total. A run that diverges counts as broken.
- **Same task.** Each run starts from the same initial field and gives all saved times on the stored grid of 1024 points. The interpolation to that grid is part of the timed work, as the expansion to the grid is for POD-Galerkin.
- **Matching.** For each surrogate, the baseline is the configuration with the least work whose validation score is at most the score of the surrogate. Work is steps times N log2(N), so the choice does not depend on a clock. The score is the one used for tuning ([tuning.md](tuning.md)). No test data is used. This rule was written before any configuration was run.
- **Not a tuned method.** The 36 configurations exceed the tuning budget of 20. The budget limits the search for a good surrogate, while this is a scan of the only two settings the solver has.
- **DMD is not matched.** Its score comes from a different task, a forecast of a run it has partly seen.
