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
