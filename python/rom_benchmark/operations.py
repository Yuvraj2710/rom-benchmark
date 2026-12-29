"""Operations of one online run, counted from the algorithms and not measured.

An operation is one real multiplication or addition. Transforms and matrix
products are counted. Vector updates, activations and exponentials are not;
docs/operations.md says how much that leaves out.
"""

import numpy as np

STAGES = 4  # evaluations of the nonlinear term per Runge-Kutta step
COMPLEX_PRODUCT = 8  # one complex multiplication and one complex addition


def transform(points):
    """A real Fourier transform: half of the usual 5 N log2 N for a complex one."""
    return 2.5 * points * np.log2(points)


def matrix_product(rows, inner, columns=1):
    return 2 * rows * inner * columns


def full_solver(points, steps_per_save, saves, output_points):
    # The nonlinear term goes to the grid, squares the field and comes back.
    steps = STAGES * saves * steps_per_save * 2 * transform(points)
    return steps + (saves + 1) * transform(output_points)


def reduced_stage(rank):
    """One evaluation of the quadratic term of a reduced model."""
    pairs = rank * (rank + 1) // 2
    return pairs + matrix_product(rank, pairs)


def pod_galerkin(rank, steps_per_save, saves, output_points):
    stage = reduced_stage(rank)
    projection = matrix_product(rank, output_points)
    expansion = matrix_product(output_points, rank, saves + 1)
    return STAGES * saves * steps_per_save * stage + projection + expansion


def dmd_forecast(rank, saves, output_points):
    """The forecast alone, without the fit or the run that the fit needs."""
    return COMPLEX_PRODUCT * rank * output_points * saves


def fno_step(width, modes, layers, points, outputs=1):
    spectral = 2 * width * transform(points) + COMPLEX_PRODUCT * width**2 * modes
    layer = spectral + matrix_product(width, width, points)
    lift = matrix_product(width, 2, points)
    head = matrix_product(2 * width, width, points) + matrix_product(outputs, 2 * width, points)
    return lift + layers * layer + head


def fno(width, modes, layers, points, saves, output_points, outputs=1):
    # Interpolation to the output grid is one transform each way per saved time.
    output = (saves + 1) * (transform(points) + transform(output_points))
    calls = -(-saves // outputs)
    return calls * fno_step(width, modes, layers, points, outputs) + output
