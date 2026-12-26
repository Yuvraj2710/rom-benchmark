# POD basis

The basis is computed in [pod.py](../python/rom_benchmark/pod.py) from all training snapshots in [0, T], with a singular value decomposition in NumPy. A test compares it with PCA from scikit-learn.

- **No mean is subtracted.** The reduced model then has only a linear and a quadratic term, and its convection term conserves energy.
- **Snapshots are low-pass filtered** at the cutoff that avoids aliasing on the stored grid. This keeps the energy property on that grid. Training data has almost nothing above the cutoff.
- **The projection error** is the distance from a field to the span of the basis. No model on that basis can do better, so it is reported separately from the error of the reduced model.

## POD against Fourier modes

![Projection error against rank](figures/projection_study.png)

The figure compares the POD basis with plain sines and cosines of the same rank, which need no training data at all.

**POD has no real advantage in this benchmark.** At low rank the two are nearly equal. At higher rank, Fourier modes represent the typical interpolation run better.

This follows from the problem, not from an error in the basis. The equation has constant coefficients on a periodic domain and the random initial fields have no preferred position. For data whose statistics do not change under translation, the POD modes are Fourier modes (Holmes, Lumley, Berkooz and Rowley, "Turbulence, Coherent Structures, Dynamical Systems and Symmetry", 2012). A finite training set gives a perturbed version of them. POD minimizes the total squared error over the training set, which is dominated by the runs with the steepest fronts, so it can lose to Fourier modes on the typical run.

Two consequences matter for reading later results:

- A POD-Galerkin model here is close to a spectral solver on a coarse grid. Its speed must be compared with such a solver, not only with the full-order one.
- The results do not show how POD-Galerkin performs on flows with a fixed geometry or a preferred location, where POD modes can be far better than generic ones.

The numbers are in [results/projection_study.json](../results/projection_study.json). To reproduce them after generating the data, run `scripts/study_projection.py` and `scripts/plot_projection_study.py`.
