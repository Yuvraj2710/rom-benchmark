# Full-order solver

The full-order model is the 1D viscous Burgers equation

    u_t + (u^2 / 2)_x = nu u_xx

on the periodic domain [0, 2 pi).

## Method

- Space: Fourier pseudo-spectral. The state is the set of modes with |k| <= K, where K is the largest integer with 3K < N for N grid points.
- Nonlinear term: u is squared on the grid and transformed back. With 3K < N, products of kept modes alias only onto modes above K, which are removed. This is the 2/3 rule (Orszag, "On the Elimination of Aliasing in Finite-Difference Schemes by Filtering High-Wavenumber Components", 1971).
- Time: classical fourth-order Runge-Kutta applied to exp(nu k^2 t) times each mode (integrating factor).

## Why not finite differences

The alternative was a conservative finite-difference scheme with RK4. Both would work. The spectral method was chosen for these reasons:

1. For nu > 0 and smooth periodic initial data the solution stays smooth, so the spatial error falls faster than any power of the grid spacing once the shock layer is resolved. The error of the reference data can then be made much smaller than the error of any surrogate.
2. The integrating factor treats diffusion exactly. Explicit RK4 on the diffusion term would need nu k^2 dt below about 2.8 for the largest wavenumber, so dt would shrink with the square of the grid spacing.
3. The dealiased system is exactly quadratic in the state, which is the form that POD-Galerkin needs. No extra approximation enters when the operators are projected.
4. The truncated nonlinear term conserves mass and energy, as the continuous one does.

## What this costs

- Spatial convergence has no fixed order to report. The measured order is the temporal one, and the spatial error is shown against N on a logarithmic scale.
- The method relies on periodicity and smoothness. It would not carry over to walls or to the inviscid limit.
- If the shock layer is not resolved, the solution shows oscillations over the whole domain. The resolution is therefore checked at the lowest viscosity.
- The convection term is still explicit and limits dt. If the solution stops being finite, the solver raises an error.

## Verification against exact solutions

![Error against grid points and time step](figures/solver_verification.png)

Two cases are compared with exact solutions of the Cole-Hopf transform, in the maximum norm:

- A steep travelling wave with nonzero mean, whose solution is known in closed form.
- A field of several modes at the lowest viscosity of the benchmark, compared with numerical quadrature of the Cole-Hopf integral. The quadrature is written in Python, shares no code with the solver, and is itself checked against a closed-form solution.

The spatial error falls faster than any fixed order and then stops at a floor set by round-off and the time step. The time order is measured only at steps where the time error is well above the spatial error, because smaller steps would measure the floor instead.

## Conservation

The C++ tests in [tests/cpp/test_conservation.cpp](../tests/cpp/test_conservation.cpp) check at the lowest viscosity that:

- the mean of u stays constant to round-off, with zero and with nonzero mean;
- the nonlinear term alone does not change the energy, even on a grid too coarse for the solution;
- the energy falls at every step, and the loss equals the time integral of nu u_x^2. The remaining mismatch shrinks at fourth order in dt.

Mass conservation is a weak check for this method, because the nonlinear term has no mean mode by construction. The energy budget is the stronger one.

## Reproduce

The numbers are in [results/solver_verification.json](../results/solver_verification.json). To reproduce them after building:

```sh
uv run --locked python scripts/verify_solver.py
uv run --locked python scripts/plot_solver_verification.py
```
