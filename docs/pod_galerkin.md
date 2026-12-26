# POD-Galerkin

## Offline assembly

With u = sum_j a_j(t) phi_j(x) and orthonormal modes phi_j, projecting Burgers onto the modes gives

    da_i/dt = -nu d_i a_i + sum over j <= k of Q_i(jk) a_j a_k

[galerkin.py](../python/rom_benchmark/galerkin.py) computes d and Q once per rank. The number of grid points does not appear in them, so the online cost depends on the rank r alone. Q has r^2 (r + 1) / 2 entries, so storage and work per evaluation grow with the cube of the rank.

- **Diagonal diffusion.** The modes are rotated within their span so that the diffusion matrix is diagonal. This does not change the model. It lets the online solver integrate diffusion exactly with the scheme of the full solver.
- **Viscosity** enters only as the factor nu in the linear term. One set of operators serves every viscosity.
- **No aliasing.** The modes contain only wavenumbers whose products the grid represents without aliasing, so the projection of the quadratic term is exact.
- **Energy.** The projected convection term neither adds nor removes energy, as in the full equation. Since diffusion only removes energy, the reduced model cannot blow up in exact time integration. It can still be inaccurate.

Tests compare the operators with a direct projection of the full equation and check the energy property.

## Online solve

[reduced_model.cpp](../cpp/src/reduced_model.cpp) integrates the model with the scheme of the full solver: exact diffusion and RK4 for convection. A run that stops being finite is stored as NaN from that time on and counted as broken in every table.

At full rank the reduced model must reproduce the full solver. A test checks this to round-off on a small grid, which exercises the assembly, the file exchange and the time integration together.

## Stability at low viscosity

![Error against rank with and without damping](figures/stability_study.png)

The question was whether the model becomes unstable at low viscosity, as reduced models of convection-dominated flows often do. The study uses fields and viscosities that belong to no split, because comparing stabilizations on a test split would be tuning on test data.

**No run became unstable.** The energy falls between all saved times, in every case and without any stabilization. This is expected here: the projected convection term conserves energy. It should not be read as a general property of POD-Galerkin. Models that subtract a mean field, use another inner product or discretize convection differently lose this protection.

**Stable does not mean accurate.** At low viscosity and low rank the error is well above the projection error. The full solution passes energy to small scales, where viscosity removes it. The truncated model has no such scales, so the energy stays in the modes that were kept and distorts them.

**Damping helps only where the front is not resolved.** The stabilization tried is an artificial viscosity that grows from near zero for the smoothest mode to a given strength for the roughest one.

- At the lowest viscosity it reduces the error at every rank, if the strength is right. The best strength falls as the rank grows.
- At the higher viscosity it does little at low rank and makes the model worse once the rank resolves the front.
- It does not restore the steep front. The largest slope becomes slightly smaller with damping.

This limits what tuning can achieve. The validation split has the viscosities of the training range, where damping is mostly harmful at useful ranks. Tuning on it will favour little or no damping, although damping would help in the extrapolation test. The strength is not adjusted by hand to correct this, because that would use knowledge of the test.

All strengths and metrics are in [results/stability_study.json](../results/stability_study.json), written by `scripts/study_stability.py`.
