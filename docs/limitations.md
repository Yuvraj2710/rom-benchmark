# What this benchmark does not show

The benchmark covers two problems with opposite results. For the Burgers equation no surrogate is worth using. For the flow past a cylinder, POD-Galerkin and the FNO are, but only inside the training range ([cylinder_comparison.md](cylinder_comparison.md)). This page lists what stands between these statements and general ones. The first sections are about the Burgers equation. Where it is known which method a restriction favours, that is stated.

## The Burgers equation

### One scalar equation in one dimension

Burgers has the convection and diffusion of a fluid, but no pressure, no incompressibility constraint, no walls and no turbulence. Its solutions here are smooth, periodic and not chaotic.

- **This favours the full solver.** A periodic, smooth, one-dimensional field is the best case for a spectral method, and one run is cheap. The main result, that a coarse grid beats every surrogate, depends on this. Where the solver needs many expensive steps, a surrogate has more to gain. The cylinder flow shows this.
- **It removes the usual advantage of POD.** The random fields have no preferred position, so the POD modes are close to plain Fourier modes ([pod.md](pod.md)). In the flow past a cylinder a few modes hold most of the motion, and POD-Galerkin does much better there ([cylinder_linear.md](cylinder_linear.md)).
- **It avoids a usual difficulty of POD-Galerkin.** The projected convection term conserves energy exactly, and no model became unstable ([pod_galerkin.md](pod_galerkin.md)). Reduced models of other flows often do.

### Energy that only decays

Nothing drives the flow. It becomes weaker and smoother with time ([datasets.md](datasets.md)).

- **This makes time extrapolation easy.** The errors on (T, 2T] are small partly because the solution becomes simpler. They do not show that a method can continue a flow that is kept in motion. The cylinder flow tests this for periodic motion only.
- **It probably helps the FNO stay stable.** No rollout broke, but in a decaying flow errors can die out as well. A forced flow could behave differently.
- **It is a hard case for DMD.** DMD suits flows with lasting oscillations or steady decay rates. Here the shape of the solution changes for as long as a front forms or merges. The poor DMD results do not carry over to periodic flows, as the cylinder shows.

### Fixed amplitude

Every initial field has a maximum absolute value of one, so that viscosity alone sets the ratio of convection to diffusion. Without this, some runs meant as extrapolation would have been equivalent to training runs ([datasets.md](datasets.md)).

- **No method was tested on another amplitude.** In principle little is lost: a field of amplitude a at viscosity nu behaves like one of amplitude one at viscosity nu / a, with time running a times as fast.
- **The methods differ in how they could use this.** POD-Galerkin solves the equation in reduced form and can take any amplitude directly. The FNO advances by a fixed time step and has only seen amplitudes up to one. After rescaling, its output times no longer match the requested ones. Without rescaling, a larger amplitude is outside its training data.

### Zero mean

The mean of every initial field is zero, and the equation keeps it so. Fronts still move and merge, but the solution as a whole is not carried along.

- **No method was tested with a mean flow.** Adding a constant to the field only moves the solution at that speed, so a mean can be removed before a prediction and restored after it. This was not tried.
- **Without that step, the results could change.** Transport over long distances is hard for methods that use a fixed set of modes when the data has a preferred position. The FNO has never seen a field with a nonzero mean.

### One family of initial fields

All fields are random sums of ten modes with the same spectrum. The test fields are new, but they come from the same distribution as the training fields. The benchmark says nothing about fields of another kind, such as rougher ones. The FNO is the method most exposed to this, because it learns from examples only.

### Extrapolation in one direction

Only viscosities below the training range were tested, down to half its lower end. Lower values and values above the range were not. Both splits of a test pair use the same fields. That isolates the effect of viscosity, but it does not give two independent samples of fields.

## The cylinder flow

- **It is a favourable case for surrogates.** One body, one parameter and an almost periodic motion mean that few patterns are needed. A flow with several parameters, a changing geometry or irregular motion would be harder. Success here says nothing about turbulence.
- **All start fields are developed vortex shedding.** Each was made at another Reynolds number in the training range. No method was tested on a flow that starts from rest or from an unrelated disturbance.
- **Extrapolation goes in one direction,** to Reynolds numbers up to 180. Values below 60 were not tested. Real wakes become three-dimensional not far above 180, so the two-dimensional flow ends there as a physical model.
- **The full solver is not tuned for speed.** It uses fast transforms and solves only tridiagonal systems, so its cost grows almost in proportion to the grid. But it finds the streamfunction twice per step, also solves for modes that are always zero, and uses the simple transform library that comes with Eigen. A tuned solver, or a time scheme that allows larger steps, would lower the speedups. This favours the surrogates.
- **Few coarse solvers were tried near the accuracy of the surrogates.** The matched one is more accurate than they are, which favours the surrogates as well. The next cheaper one is less accurate than both and not much faster ([figure](figures/cylinder_comparison.png)).
- **The error of the reference is close to those of the surrogates.** It is up to about 0.1 at Re = 180 and less below ([cylinder_datasets.md](cylinder_datasets.md#result)). The errors here measure how well a method reproduces this solver, not the true flow.
- **The FNO search ended at the edge of its settings,** and the chosen rank and damping of POD-Galerkin are the largest tried. Better models of both kinds probably exist.
- **There is one training set of 64 runs,** and smaller ones were not tried. Each test split has 32 runs. The main statements were checked again on 64 new runs per split, and one did not hold ([cylinder_retest.md](cylinder_retest.md)). Medians over so few runs can be uncertain, above all for POD-Galerkin after T.

## The methods

Unless stated otherwise, these points are about the Burgers equation.

- **Few versions of each method were tested.** Not tested are, among others, POD-Galerkin with shifted bases, parametric DMD, and an FNO with the equation in its loss. A negative result for one version is not a negative result for the family.
- **Changes to the FNO were tried only around one network.** Conserving the mean, an energy term, several saved times per call and training on rollouts gave no clear overall gain ([improved_fno.md](improved_fno.md)). Width, depth and learning rate stayed fixed, and each configuration was trained once.
- **Separate POD bases were tried in one form,** with groups by steepness. They helped the typical run inside the training range only ([local_bases.md](local_bases.md)).
- **The learned correction of the coarse solver is built for this equation.** Its product form follows from the Cole-Hopf transform, which already solves the Burgers equation exactly. Nothing here shows that such a correction works for another equation, or that it would lose to a finer grid in two or three dimensions ([learned_correction.md](learned_correction.md)).
- **The size of the training set was varied only downwards,** from 256 to 32 runs and inside the training range ([training_size.md](training_size.md)). The error of the FNO was still falling at 256 runs, so more data could help it. All other results use 256 runs.
- **The search was small.** Twenty configurations per method find a good one, not the best one. An equal number of configurations is also not equal effort, since one FNO training costs far more than one POD rank ([tuning.md](tuning.md)).
- **The rank of POD-Galerkin was capped at 81** for reasons of cost. A higher rank is more accurate and slower.
- **DMD solves a different task.** It sees the run up to T, which the others do not, and it cannot predict a new run at all. Its numbers should not be ranked against theirs without this in mind.
- **The FNO works in single precision, everything else in double.** This is common for networks and makes its arithmetic cheaper. The effect on its error and time was not measured.

## The hardware

- **Times come from five virtual machines on shared hardware,** with three types of server processor, on one thread and one run at a time ([cost.md](cost.md)). Other processors give other ratios. The number of operations does not depend on the machine ([operations.md](operations.md)).
- **No prediction was timed on a GPU,** for either problem. Predicting many runs at once on a GPU is where a network is used best. This setting favours the full solver and POD-Galerkin over the FNO, and the FNO could be much faster there. Its error would hardly change, and the coarse solver could run on a GPU as well.
- **The training time of the FNO is only a rough figure.** It was measured on a laptop that was running other programs ([fno_results.md](fno_results.md)).
- **The programs are in different languages.** The solvers and POD-Galerkin are C++, DMD is NumPy and the FNO is PyTorch. Times compare these programs, not the algorithms alone.
- **Power consumption and peak memory were not measured.**

## The statistics

These points are about the Burgers equation. Those for the cylinder flow are above.

- **There is one training set,** from one random seed. The spread given for the FNO covers its initial weights and the order of its data. It does not cover the choice of training runs, for any method. Only the study of smaller training sets draws several subsets, all from this one set.
- **Each test has 64 runs.** The main statements were checked again on 128 new runs per test ([retest.md](retest.md)). The maximum is the worst of the runs and not a bound on what can happen.
- **The reference data comes from the solver used as the baseline.** Both share the same method, so very small errors of the coarse solver show agreement and not accuracy. The solver was checked against exact solutions separately ([solver.md](solver.md)), and the typical relative L2 errors of all surrogates are far larger than the error of the reference.

## What remains

The numbers belong to these two problems. Four lessons about how to compare can be used elsewhere:

- A speedup should be measured against a solver of equal accuracy, not against the solver that made the data. For the Burgers equation that choice reverses the conclusion about POD-Galerkin. For the cylinder flow it does not.
- A small error inside the training range does not imply a small one outside it. Both POD-Galerkin and the FNO became several times less accurate outside it, in both problems.
- The typical run hides the worst one, so both should be reported.
- The result of one problem does not carry over to another, not even the ranking against the full solver.
