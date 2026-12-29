# Solver for the flow past a cylinder

This is the full-order model of the second problem: two-dimensional incompressible flow past a circular cylinder at rest. Lengths are in diameters and velocities in units of the free stream, so the Reynolds number is the only parameter. The solver agrees with published values, and the largest remaining error is that of the finite domain ([below](#against-published-values)).

## Equations

The unknowns are the vorticity w and the streamfunction psi:

    w_t + u . grad w = laplace w / Re,    laplace psi = -w,    u = (psi_y, -psi_x)

There is no pressure in them, and the flow is free of divergence by construction. The price is that vorticity has no boundary condition at the wall. It must be found from the condition that the fluid sticks there.

## Method

- **Grid.** Polar, with equal steps in the angle and in the logarithm of the radius. Rings are close together at the wall, where the flow changes fastest, and far apart outside. In these coordinates both the Laplace operator and the convection term have the simple form that they have on a rectangle, apart from a factor r^2.
- **Angle.** Fourier modes, with the 2/3 rule for products as in the [Burgers solver](solver.md).
- **Radius.** Fourth order. Diffusion and the streamfunction use the three-point formula of Numerov, so each Fourier mode needs only tridiagonal systems. Convection uses five-point differences. A first version had second order. On its usual grid the shedding frequency was about 0.4 percent too low, which adds up to a visible shift over a long run.
- **Kept modes.** Mode m changes like r^-m at the wall. Modes that the rings cannot resolve are left out, because the condition at the wall fails for them and the solution blows up.
- **Time.** Backward differences of second order. Diffusion is implicit, since the thin rings at the wall would otherwise force a tiny step. Convection is extrapolated from the last two steps, which limits the step.
- **Wall.** The equations are linear in the wall vorticity of each mode. The response to it is computed once, and in every step the value is chosen for which the fluid sticks to the wall. The mean over the angle is different: there the pressure must return to its value after one turn around the cylinder, which fixes the normal derivative of the mean vorticity.
- **Outer edge.** Outside the grid the flow is taken to have no vorticity, so each mode of the streamfunction falls with a known power of the radius. This lets the flow leave freely. The wake does carry vorticity, so it is damped smoothly before it reaches the edge.
- **Forces.** Friction follows from the wall vorticity and pressure from its normal derivative.

The alternative was a rectangular grid on which the cylinder is an added force. It is easier to extend to other bodies, but less accurate at the wall, where drag and lift come from.

## Tests

[tests/cpp/test_cylinder.cpp](../tests/cpp/test_cylinder.cpp) checks that:

- the solver converges at fourth order in the radius and at second order in time to a constructed flow that varies in space and time, with the source term that makes it an exact solution;
- the fluid sticks to the wall;
- drag and lift agree with a second formula, the rate of change of the first moments of the vorticity, which uses the whole field and not the wall;
- a symmetric flow stays symmetric and has no lift.

## Grid, time step and domain

Each series varies one setting. The runs last 150 time units.

Steady flow at Re = 40, measured at the end:

<!-- begin steady -->
| Varied | Angles | Rings | Damped beyond | Time step | Drag | Wake length | Separation (degrees) |
|---|---|---|---|---|---|---|---|
| Domain | 256 | 133 | 10 | 0.005 | 1.542 | 2.175 | 126.4 |
| Domain | 256 | 160 | 20 | 0.005 | 1.515 | 2.234 | 126.3 |
| Domain | 256 | 187 | 40 | 0.005 | 1.505 | 2.242 | 126.3 |
| Domain | 256 | 214 | 80 | 0.005 | 1.500 | 2.242 | 126.4 |
| Rings | 192 | 57 | 20 | 0.005 | 1.519 | 2.261 | 126.1 |
| Rings | 192 | 80 | 20 | 0.005 | 1.513 | 2.235 | 126.3 |
| Rings | 192 | 113 | 20 | 0.005 | 1.514 | 2.234 | 126.3 |
| Rings | 192 | 160 | 20 | 0.005 | 1.515 | 2.234 | 126.3 |
<!-- end steady -->

Vortex shedding at Re = 100, averaged over the whole periods in the last 30 percent of the run:

<!-- begin periodic -->
| Varied | Angles | Rings | Damped beyond | Time step | Strouhal number | Mean drag | Lift amplitude |
|---|---|---|---|---|---|---|---|
| Angles | 64 | 113 | 20 | 0.005 | 0.1544 | 1.160 | 0.275 |
| Angles | 96 | 113 | 20 | 0.005 | 0.1619 | 1.253 | 0.313 |
| Angles | 128 | 113 | 20 | 0.005 | 0.1654 | 1.335 | 0.327 |
| Angles | 192 | 113 | 20 | 0.005 | 0.1650 | 1.327 | 0.327 |
| Angles | 256 | 113 | 20 | 0.005 | 0.1650 | 1.325 | 0.327 |
| Domain | 256 | 133 | 10 | 0.005 | 0.1679 | 1.350 | 0.382 |
| Domain | 256 | 160 | 20 | 0.005 | 0.1651 | 1.330 | 0.327 |
| Domain | 256 | 187 | 40 | 0.005 | 0.1642 | 1.320 | 0.320 |
| Rings | 192 | 57 | 20 | 0.005 | 0.1650 | 1.273 | 0.333 |
| Rings | 192 | 80 | 20 | 0.005 | 0.1649 | 1.307 | 0.326 |
| Rings | 192 | 113 | 20 | 0.005 | 0.1650 | 1.327 | 0.327 |
| Rings | 192 | 160 | 20 | 0.005 | 0.1651 | 1.331 | 0.327 |
| Rings | 192 | 226 | 20 | 0.005 | 0.1651 | 1.332 | 0.327 |
| Time step | 128 | 113 | 20 | 0.01 | 0.1654 | 1.335 | 0.328 |
| Time step | 128 | 113 | 20 | 0.005 | 0.1654 | 1.335 | 0.327 |
| Time step | 128 | 113 | 20 | 0.0025 | 0.1654 | 1.335 | 0.327 |
<!-- end periodic -->

- **Rings.** From 113 rings on, the Strouhal number, the lift and the wake length change by less than 0.1 percent. The drag at Re = 100 needs more rings and still changes by 0.3 percent up to 160. The changes do not follow a clear order here, unlike in the test with the constructed flow. The coarsest grids are too coarse for that.
- **Angles.** 96 are too few, and from 128 on little changes in this domain. Far from the cylinder the points on a ring are far apart, so a larger domain needs more of them. If the wake is not resolved there, a larger domain makes the results worse and not better.
- **Time step.** Its error is far below the others, even for the largest step.
- **Domain.** This is the largest error. Damping beyond 20 diameters instead of 40 raises the drag by 0.7 percent at both Reynolds numbers and the Strouhal number by 0.5 percent.

In the benchmark all methods will be compared in the same domain, so the error of the domain is the same for all of them. It matters for the comparison with other work.

## Against published values

**Re = 40.** Gautier, Biau and Lamballais, "A reference solution of the flow over a circular cylinder at Re = 40" ([arXiv:1310.6641](https://arxiv.org/abs/1310.6641), 2013), give a drag of 1.493, a wake length of 2.236 and separation at 126.4 degrees from the front. The wake length and the angle agree to about 0.3 percent or better for damping beyond 20 diameters or more. The drag falls towards their value as the domain grows, and is still about 0.5 percent higher in the largest one.

**Re = 100.** Published values scatter more. Li, Wang and Zhang, "Fourth- and higher-order finite element methods for the incompressible Navier-Stokes equations with Dirichlet boundary conditions" ([arXiv:2506.06863](https://arxiv.org/abs/2506.06863), 2025), list results of nine studies including their own. The mean drag lies between 1.33 and 1.42, the lift amplitude between 0.25 and 0.36, and the Strouhal number between 0.160 and 0.175. The Strouhal number and the lift of this solver are inside these ranges for damping beyond 20 diameters or more. Its drag of 1.33 is at the lower end, and slightly below it in the largest domain. A larger domain lowers the drag, as the table above shows, so the domains of the studies may explain part of the scatter. This was not checked.

## Limits

- **It needs enough rings.** Below about 50 at Re = 100, the solution blows up at the wall, where most of the thin layer then lies between the first two rings.
- The flow is two-dimensional. Behind a real cylinder it becomes three-dimensional at a Reynolds number of about 190 (Barkley and Henderson, "Three-dimensional Floquet stability analysis of the wake of a circular cylinder", 1996), so higher ones are not used here.
- The method is tied to a single circular cylinder.
- The scheme does not conserve energy exactly, unlike the one for the Burgers equation.

## Reproduce

The numbers are in [results/cylinder_verification.json](../results/cylinder_verification.json). To reproduce them after building:

```sh
uv run --locked python scripts/verify_cylinder.py
```
