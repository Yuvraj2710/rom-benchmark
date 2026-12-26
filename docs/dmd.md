# DMD

[dmd.py](../python/rom_benchmark/dmd.py) implements exact DMD (Tu, Rowley, Luchtenburg, Brunton and Kutz, "On dynamic mode decomposition: theory and applications", 2014). It finds the linear map that best takes each snapshot to the next, at a given rank, and continues the run with the eigenvalues of that map. The amplitudes are a least-squares fit to the first snapshot. A test compares eigenvalues and predictions with PyDMD.

## What it can and cannot do

| Task | Supported | Reason |
|---|---|---|
| Continue a run in time at a fixed viscosity | yes | This is what the model describes |
| One model per viscosity | yes | Each run of a test split gets its own model, fitted to that run on [0, T] |
| Predict an unseen initial field | no | The map is fitted to one run. For a nonlinear equation it does not hold for other fields |
| Predict an unseen viscosity | no | Viscosity is not an input of the model |

DMD therefore appears only in the time-extrapolation part of the comparison. Its error on [0, T] measures a fit to data it has seen, not a prediction, and is marked that way. Extensions such as parametric DMD exist and are not tested here.

## Limits to keep in mind

- **It has more information than the other methods.** It sees the run up to T. The others see only the initial field.
- **High ranks fit rounding errors.** The snapshots of a smooth decaying run have singular values that fall quickly to round-off. Modes beyond that point are noise, and some have growing eigenvalues. Predictions at such ranks can grow without bound and depend on the platform. No eigenvalue is removed or clipped by hand; the rank is the only control.
