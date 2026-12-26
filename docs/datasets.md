# Datasets

## Initial conditions

Each initial field is a sum of the modes k = 1 to 10. The cosine and sine coefficients are independent normal numbers with standard deviation exp(-(k/3)^2 / 2), and the field is then scaled to a maximum absolute value of one.

- The scaling matters for the extrapolation test. Burgers depends on the ratio of amplitude times length to viscosity, not on viscosity alone. With random amplitudes, a weak field at low viscosity would be equivalent to a strong field at a higher one, and a test meant as extrapolation could fall inside the training range. With fixed amplitude and domain length, viscosity alone sets this ratio.
- The mean is zero. A nonzero mean only moves the solution at constant speed (Galilean invariance), so this restriction removes a kind of transport that is hard for linear-subspace methods. It is a limitation of the benchmark.
- Every field has its own random stream, named by a seed, a split number and an index. Adding fields does not change the existing ones.
- The random numbers come from `std::mt19937_64` seeded by `std::seed_seq`, whose output the C++ standard fixes. The conversion to normal numbers (Box-Muller) is written out, because the standard library's own version differs between platforms.

## Time horizon, grid and time step

![Errors against grid points and time step, and energy against time](figures/design_study.png)

The rules were fixed before measuring, and the study uses a random stream that no dataset uses.

- **Time horizon.** T is the smallest power of two for which 95% of the fields would have formed a shock by T/2 without viscosity. The breaking time of an inviscid solution is 1 / max(-u0'). Training data on [0, T] then contains steep fronts for most of its length.
- **Resolution.** The coarsest grid and the largest time step whose worst error stays below 1e-6 in the maximum norm. The worst case is taken over all sampled fields, all saved times in [0, 2T] and all common grid points, at the lowest viscosity. The reference is a run with a finer grid and a smaller step.

A test compares the settings in [benchmark.py](../python/rom_benchmark/benchmark.py) with what these rules give in [results/design_study.json](../results/design_study.json). The study is rerun with `scripts/study_design.py` and plotted with `scripts/plot_design_study.py`.

**What this means for time extrapolation.** Nothing drives the flow, so its energy only decays, as the right panel shows. On (T, 2T] the solution is weaker than on [0, T]. A method that predicts too much damping can therefore look acceptable in absolute error, so errors are reported relative to the solution at the same time. Good results on (T, 2T] would not show that a method can extrapolate a flow that is forced.
