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
