# Datasets of the cylinder flow

The solver is described in [cylinder_solver.md](cylinder_solver.md). Lengths are in diameters and times in the time that the free stream needs for one diameter.

## Runs

Every run starts from vortex shedding at one Reynolds number, which then jumps to another at t = 0. The flow adapts and settles into the shedding of the new Reynolds number. A method gets the vorticity at t = 0 and the new Reynolds number, and must predict what follows.

- **Why not start from rest.** The wake then needs long to become unstable, and the moment depends on tiny disturbances. The comparison would measure how well a method guesses that moment.
- **Why not start from settled shedding.** Every run would be one closed orbit. A method could then succeed by storing orbits, and only one number, the phase, would differ between runs of equal Reynolds number.
- **How a start is made.** From one field of settled shedding at Re = 100, the flow runs for 50 to 58 time units at a random Reynolds number between 60 and 140. The range of 8 covers a full period at every Reynolds number, so all phases occur. Seed, stream and index fix both random numbers.
- **Two dimensions.** Reynolds numbers stay at or below 180, because the wake behind a real cylinder becomes three-dimensional at about 190.

## Rules for run length, grid and time step

These rules were fixed before the study was run. It uses a random stream that no dataset uses.

- **Time horizon.** T is the smallest multiple of ten after which the lift amplitude of 95 percent of the runs stays within 5 percent of its final value. Data on [0, T] then contain the change and its end, and the part (T, 2T] is almost periodic. The rule uses 32 runs over the training range.
- **Resolution.** The number of rings, the number of angles and the time step are each varied alone, against a run with 256 angles, 225 rings and a time step of 0.0025. Each is set to the coarsest value whose error stays below 0.05 at every saved time in [0, 2T], for runs at Re = 62, 100, 140 and 180. The candidates are 85, 113 and 169 rings, 128 and 192 angles, and steps of 0.01 and 0.005. If none meets the rule, finer candidates are added and this page says so. A setting for which a run blows up does not meet it.
- **Added after the first study.** No number of rings met the rule: with 169 the error reached 0.079 at Re = 180. The errors fall slowly enough that the reference with 225 rings is itself not accurate enough to judge finer grids. So 169, 225 and 281 rings are compared with 337, with the 192 angles and the time step of 0.005 that the first study chose. The tolerance stays.
- **Error.** The L2 norm of the velocity error over the region where the wake is not damped, divided by the root mean square norm of the velocity fluctuations in the second half of the run. The mean flow has an error of one. A shedding of the right strength with an unrelated phase has an error of about 1.4.

The outer radius is 30 and the damping starts at 20, as on the solver page. This domain has an error of its own, but it is the same for all methods.

## Result

<!-- begin resolution -->
| Varied | Value | Compared with | Re = 62 | Re = 100 | Re = 140 | Re = 180 |
|---|---|---|---|---|---|---|
| Angles | 128 | 256 | 0.066 | 0.260 | 0.599 | 0.953 |
| Angles | 192 | 256 | 0.007 | 0.011 | 0.020 | 0.048 |
| Time step | 0.01 | 0.0025 | 0.005 | blows up | blows up | blows up |
| Time step | 0.005 | 0.0025 | 0.001 | 0.002 | 0.003 | 0.004 |
| Rings | 85 | 225 | 0.171 | 0.227 | 0.354 | 0.462 |
| Rings | 113 | 225 | 0.093 | 0.124 | 0.168 | 0.237 |
| Rings | 169 | 225 | 0.021 | 0.028 | 0.048 | 0.079 |
| Rings | 169 | 337 | 0.030 | 0.042 | 0.074 | 0.134 |
| Rings | 225 | 337 | 0.010 | 0.014 | 0.026 | 0.052 |
| Rings | 281 | 337 | 0.003 | 0.004 | 0.008 | 0.015 |
<!-- end resolution -->

- **Time horizon.** T = 50. The lift of 95 percent of the runs has settled after 43.4 time units.
- **Angles and time step.** 192 angles and a step of 0.005. The larger step blows up in three of the four runs on the finest grid.
- **Rings.** 281. With 225 the error is 0.052 at Re = 180, just above the tolerance.
- **What the errors mean.** The references are not exact either. From 225 to 281 rings the error falls as expected of a method of about third order, not fourth. This would put the true error of 281 rings at Re = 180 near 0.03 and not at 0.015. The errors of angles and rings can add up. At Re = 180, a method with an error below about 0.1 is therefore as accurate as the data can show. At lower Reynolds numbers this limit is lower.

## Splits

<!-- begin splits -->
| Split | Runs | Reynolds numbers | Strouhal number | Mean drag | Lift amplitude |
|---|---|---|---|---|---|
| `train` | 64 | 60 to 140 | 0.136 to 0.181 | 1.315 to 1.391 | 0.124 to 0.466 |
| `validation` | 16 | 60 to 140 | 0.138 to 0.180 | 1.315 to 1.385 | 0.132 to 0.459 |
| `test_interpolation` | 32 | 60 to 140 | 0.136 to 0.181 | 1.315 to 1.389 | 0.126 to 0.463 |
| `test_extrapolation` | 32 | 140 to 180 | 0.181 to 0.192 | 1.314 to 1.318 | 0.471 to 0.606 |
| `new_test_interpolation` | 64 | 60 to 140 | 0.136 to 0.181 | 1.315 to 1.393 | 0.122 to 0.463 |
| `new_test_extrapolation` | 64 | 140 to 180 | 0.181 to 0.192 | 1.314 to 1.318 | 0.468 to 0.607 |
<!-- end splits -->

The last three columns are the smallest and largest value over the runs, measured on (T, 2T].

- **Reynolds numbers** are the midpoints of equal intervals, and those of the two new splits lie a quarter into theirs. None appears in two splits. Run i of both splits of a test pair starts from the same field, and the difference between them is due to the Reynolds number alone.
- **Extrapolation** uses starts from the training range, and Reynolds numbers above it.
- **The new splits** were made after version 1.2.0 and used once, to check its results ([cylinder_retest.md](cylinder_retest.md)).
- **Use.** Models are fitted to `train` on [0, T] and tuned on `validation` on [0, T]. Nothing from (T, 2T] is used for either.
- **Stored fields.** The vorticity at every 0.4 time units over [0, 2T], on all rings and 128 angles. The solver keeps no mode above 63, so nothing is lost. Velocity, drag and lift follow from the vorticity.

## Generate and check

```sh
uv run --locked python scripts/generate_cylinder_data.py
uv run --locked python scripts/generate_cylinder_data.py --new
```

The first command takes about an hour on the machine that made the record, and 10 GB in `data/`. The second makes the two new splits. It took 80 minutes next to other programs and needs another 9 GB. The values of the first run of each split at 2T, and those of a short run, are compared with [results/cylinder_manifest.json](../results/cylinder_manifest.json), which also holds checksums. The new splits have their [own record](../results/cylinder_manifest_new.json). CI repeats only the short run. At the wall, the fluid moves by less than 1e-13 of the free stream in every stored field, apart from the mean over the angle, which has no such condition of its own ([solver](cylinder_solver.md#method)).

The study is repeated with `scripts/study_cylinder_design.py` and `scripts/study_cylinder_rings.py`. A test compares the settings in [cylinder_data.py](../python/rom_benchmark/cylinder_data.py) with what the rules give.
