# Solver for the flow past a cylinder

This is the full-order model of the second problem: two-dimensional incompressible flow past a circular cylinder at rest. Lengths are in diameters and velocities in units of the free stream, so the Reynolds number is the only parameter. The solver agrees with published values, and the largest remaining error is that of the finite domain ([below](#against-published-values)).

## Equations

The unknowns are the vorticity w and the streamfunction psi:

    w_t + u . grad w = laplace w / Re,    laplace psi = -w,    u = (psi_y, -psi_x)

There is no pressure in them, and the flow is free of divergence by construction. The price is that vorticity has no boundary condition at the wall. It must be found from the condition that the fluid sticks there.

## Method

- **Grid.** Polar, with equal steps in the angle and in the logarithm of the radius. Rings are close together at the wall, where the flow changes fastest, and far apart outside. In these coordinates both the Laplace operator and the convection term have the simple form that they have on a rectangle, apart from a factor r^2.
- **Angle.** Fourier modes, with the 2/3 rule for products as in the [Burgers solver](solver.md).
- **Radius.** Central differences of second order. Each Fourier mode then needs only tridiagonal systems, for diffusion and for the streamfunction.
- **Time.** Backward differences of second order. Diffusion is implicit, since the thin rings at the wall would otherwise force a tiny step. Convection is extrapolated from the last two steps, which limits the step.
- **Wall.** The equations are linear in the wall vorticity of each mode. The response to it is computed once, and in every step the value is chosen for which the fluid sticks to the wall. The mean over the angle is different: there the pressure must return to its value after one turn around the cylinder, which fixes the normal derivative of the mean vorticity.
- **Outer edge.** Outside the grid the flow is taken to have no vorticity, so each mode of the streamfunction falls with a known power of the radius. This lets the flow leave freely. The wake does carry vorticity, so it is damped smoothly before it reaches the edge.
- **Forces.** Friction follows from the wall vorticity and pressure from its normal derivative.

The alternative was a rectangular grid on which the cylinder is an added force. It is easier to extend to other bodies, but less accurate at the wall, where drag and lift come from.

## Tests

[tests/cpp/test_cylinder.cpp](../tests/cpp/test_cylinder.cpp) checks that:

- the solver converges at second order to a constructed flow that varies in space and time, with the source term that makes it an exact solution, for grid and time step together and for the time step alone;
- the fluid sticks to the wall;
- drag and lift agree with a second formula, the rate of change of the first moments of the vorticity, which uses the whole field and not the wall;
- a symmetric flow stays symmetric and has no lift.

## Grid, time step and domain

Each series varies one setting. The runs last 150 time units.

Steady flow at Re = 40, measured at the end:

<!-- begin steady -->
| Varied | Angles | Rings | Damped beyond | Time step | Drag | Wake length | Separation (degrees) |
|---|---|---|---|---|---|---|---|
| Domain | 256 | 133 | 10 | 0.005 | 1.542 | 2.171 | 126.4 |
| Domain | 256 | 160 | 20 | 0.005 | 1.515 | 2.230 | 126.3 |
| Domain | 256 | 187 | 40 | 0.005 | 1.505 | 2.239 | 126.3 |
| Domain | 256 | 214 | 80 | 0.005 | 1.500 | 2.238 | 126.4 |
| Rings | 128 | 80 | 20 | 0.01 | 1.514 | 2.224 | 126.3 |
| Rings | 128 | 113 | 20 | 0.01 | 1.517 | 2.231 | 126.3 |
| Rings | 128 | 160 | 20 | 0.01 | 1.518 | 2.235 | 126.3 |
| Rings | 128 | 226 | 20 | 0.01 | 1.518 | 2.236 | 126.3 |
<!-- end steady -->

Vortex shedding at Re = 100, averaged over the whole periods in the last 30 percent of the run:

<!-- begin periodic -->
| Varied | Angles | Rings | Damped beyond | Time step | Strouhal number | Mean drag | Lift amplitude |
|---|---|---|---|---|---|---|---|
| Angles | 64 | 160 | 20 | 0.005 | 0.1552 | 1.180 | 0.286 |
| Angles | 96 | 160 | 20 | 0.005 | 0.1622 | 1.275 | 0.320 |
| Angles | 128 | 160 | 20 | 0.005 | 0.1646 | 1.327 | 0.329 |
| Angles | 192 | 160 | 20 | 0.005 | 0.1643 | 1.327 | 0.330 |
| Angles | 256 | 160 | 20 | 0.005 | 0.1643 | 1.327 | 0.330 |
| Domain | 256 | 133 | 10 | 0.005 | 0.1672 | 1.347 | 0.385 |
| Domain | 256 | 160 | 20 | 0.005 | 0.1643 | 1.327 | 0.330 |
| Domain | 256 | 187 | 40 | 0.005 | 0.1635 | 1.317 | 0.325 |
| Rings | 192 | 80 | 20 | 0.005 | 0.1623 | 1.293 | 0.340 |
| Rings | 192 | 113 | 20 | 0.005 | 0.1637 | 1.318 | 0.332 |
| Rings | 192 | 160 | 20 | 0.005 | 0.1643 | 1.327 | 0.330 |
| Rings | 192 | 226 | 20 | 0.005 | 0.1647 | 1.331 | 0.329 |
| Time step | 128 | 160 | 20 | 0.01 | 0.1646 | 1.327 | 0.329 |
| Time step | 128 | 160 | 20 | 0.005 | 0.1646 | 1.327 | 0.329 |
| Time step | 128 | 160 | 20 | 0.0025 | 0.1645 | 1.327 | 0.329 |
<!-- end periodic -->

- **Rings.** The spacing falls by a factor of about 1.4 from one grid to the next, so second order should halve the changes. In most columns they halve or shrink faster. The last changes of the Strouhal number and the lift at Re = 100 shrink a little more slowly.
- **Angles.** 96 are too few, and from 128 on little changes in this domain. Far from the cylinder the points on a ring are far apart, so a larger domain needs more of them. If the wake is not resolved there, a larger domain makes the results worse and not better.
- **Time step.** Its error is far below the others, even for the largest step.
- **Domain.** This is the largest error. Damping beyond 20 diameters instead of 40 raises the drag by about 0.7 percent and the Strouhal number by 0.5 percent.

In the benchmark all methods will be compared in the same domain, so the error of the domain is the same for all of them. It matters for the comparison with other work.

## Against published values

**Re = 40.** Gautier, Biau and Lamballais, "A reference solution of the flow over a circular cylinder at Re = 40" ([arXiv:1310.6641](https://arxiv.org/abs/1310.6641), 2013), give a drag of 1.493, a wake length of 2.236 and separation at 126.4 degrees from the front. The wake length and the angle agree to about 0.3 percent or better for damping beyond 20 diameters or more. The drag falls towards their value as the domain grows, and is still about 0.5 percent higher in the largest one.

**Re = 100.** Published values scatter more. Li, Wang and Zhang, "Fourth- and higher-order finite element methods for the incompressible Navier-Stokes equations with Dirichlet boundary conditions" ([arXiv:2506.06863](https://arxiv.org/abs/2506.06863), 2025), list results of nine studies including their own. The mean drag lies between 1.33 and 1.42, the lift amplitude between 0.25 and 0.36, and the Strouhal number between 0.160 and 0.175. The Strouhal number and the lift of this solver are inside these ranges for damping beyond 20 diameters or more. Its drag of 1.33 is at the lower end, and slightly below it in the largest domain. A larger domain lowers the drag, as the table above shows, so the domains of the studies may explain part of the scatter. This was not checked.

## Limits

- The flow is two-dimensional. Behind a real cylinder it becomes three-dimensional at a Reynolds number of about 190 (Barkley and Henderson, "Three-dimensional Floquet stability analysis of the wake of a circular cylinder", 1996), so higher ones are not used here.
- The method is tied to a single circular cylinder.
- The scheme does not conserve energy exactly, unlike the one for the Burgers equation.

## Reproduce

The numbers are in [results/cylinder_verification.json](../results/cylinder_verification.json). To reproduce them after building:

```sh
uv run --locked python scripts/verify_cylinder.py
```
