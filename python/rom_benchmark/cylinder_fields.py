"""Velocities, forces and grids of vorticity fields of the cylinder flow.

Fields have the shape [..., ring, angle], and modes [..., ring, wavenumber]. The
differences are those of cpp/src/cylinder.cpp.
"""

from functools import cached_property

import numpy as np
from scipy.interpolate import make_interp_spline

from rom_benchmark.cylinder import WALL, Grid

FIRST = np.array([-25, 48, -36, 16, -3]) / 12  # derivative at the first of five points
SECOND = np.array([-3, -10, 18, -6, 1]) / 12  # at the second
CENTRE = np.array([1, -8, 0, 8, -1]) / 12


def to_modes(fields):
    return np.fft.rfft(fields, norm="forward")


def to_fields(modes, angles):
    """On any number of angles. Modes that these cannot hold are cut."""
    kept = np.zeros((*modes.shape[:-1], angles // 2 + 1), dtype=complex)
    # The last mode of the grid has no phase, so it is left out.
    count = min(modes.shape[-1], angles // 2)
    kept[..., :count] = modes[..., :count]
    return np.fft.irfft(kept, n=angles, norm="forward")


def move(fields, source, target):
    """The same fields on another grid with the same outer radius."""
    if (source.outer, source.sponge) != (target.outer, target.sponge):
        raise ValueError("the grids cover different domains")
    result = to_fields(to_modes(fields), target.angles)
    if source.rings != target.rings:
        # A spline of high order, so that its error is below that of the solver.
        axis = np.linspace(0, 1, source.rings)
        result = make_interp_spline(axis, result, k=5, axis=-2)(np.linspace(0, 1, target.rings))
    return result


def _derivative(rings, spacing):
    """Matrix of the derivative in log(r)."""
    d = np.zeros((rings, rings))
    for j in range(2, rings - 2):
        d[j, j - 2 : j + 3] = CENTRE
    d[0, :5], d[1, :5] = FIRST, SECOND
    d[-1, -5:], d[-2, -5:] = -FIRST[::-1], -SECOND[::-1]
    return d / spacing


def apply(matrices, modes):
    """Matrices [wavenumber, new, ring] times modes [..., ring, wavenumber].

    One product of real matrices per wavenumber, far faster than a sum over complex numbers.
    """
    columns = np.moveaxis(modes, (-1, -2), (0, 1)).reshape(len(matrices), modes.shape[-2], -1)
    columns = np.ascontiguousarray(columns, dtype=complex)
    real = columns.view(float)
    result = np.matmul(matrices, real).view(complex)
    result = result.reshape(len(matrices), matrices.shape[1], *modes.shape[:-2])
    return np.moveaxis(result, (0, 1), (-1, -2))


def wall_forces(modes, reynolds, spacing):
    """Parts of the force from pressure and from friction, lift + i drag each.

    The pressure along the wall follows from the derivative of the vorticity there.
    """
    first = modes[..., :5, 1]
    number = np.reshape(reynolds, np.shape(reynolds) + (1,) * (first.ndim - 1 - np.ndim(reynolds)))
    scale = -4 * np.pi * WALL / number
    return scale * (first @ FIRST) / spacing, -scale * first[..., 0]


class Flow:
    """Linear maps from the vorticity of one grid to its streamfunction and velocity."""

    def __init__(self, grid: Grid):
        self.grid = grid
        self.radii = grid.radii()
        self.spacing = np.log(grid.outer / WALL) / (grid.rings - 1)
        self.modes = grid.angles // 2 + 1

    @cached_property
    def streamfunctions(self):
        """Matrices [wavenumber, ring, ring] without the free stream."""
        n, part = self.grid.rings, self.spacing**2 / 12
        average = 10 * np.eye(n) + np.eye(n, k=1) + np.eye(n, k=-1)
        average[0] = 0
        load = -part * average * self.radii**2
        result = np.empty((self.modes, n, n))
        for m in range(1, self.modes):
            side = 1 - part * m**2
            matrix = side * (np.eye(n, k=1) + np.eye(n, k=-1)) - (2 + 10 * part * m**2) * np.eye(n)
            matrix[-1, -1] += side * np.exp(-self.spacing * m)
            matrix[0] = np.eye(n)[0]
            result[m] = np.linalg.solve(matrix, load)
        # The mean starts at the wall with zero value and zero derivative.
        mean = np.zeros((n, n))
        mean[1, :4] = -part / 30 * np.array([97, 114, -39, 8]) * self.radii[:4] ** 2
        for j in range(1, n - 1):
            mean[j + 1] = 2 * mean[j] - mean[j - 1] + load[j]
        result[0] = mean
        return result

    def velocity(self, modes, stream=1.0):
        """Modes of the outward velocity and of the one along the angle."""
        psi = apply(self.streamfunctions, modes)
        psi[..., 1] -= 0.5j * stream * self._free
        outward = 1j * np.arange(self.modes) * psi / self.radii[:, None]
        along = -np.einsum("ij,...jm->...im", self._difference, psi) / self.radii[:, None]
        return outward, along

    @cached_property
    def _difference(self):
        return _derivative(self.grid.rings, self.spacing)

    @cached_property
    def _free(self):
        """The potential flow around the cylinder, which has no vorticity.

        It is found with the matrices of the solver, whose free stream enters
        at the outer edge.
        """
        n, part = self.grid.rings, self.spacing**2 / 12
        matrix = (1 - part) * (np.eye(n, k=1) + np.eye(n, k=-1)) - (2 + 10 * part) * np.eye(n)
        matrix[-1, -1] += (1 - part) * np.exp(-self.spacing)
        matrix[0] = np.eye(n)[0]
        edge = np.zeros(n)
        edge[-1] = -2 * (1 - part) * self.radii[-1] * np.sinh(self.spacing)
        return np.linalg.solve(matrix, edge)

    @cached_property
    def energy_factors(self):
        """Matrices [wavenumber, ring, ring] whose product with a mode of the vorticity
        has the norm of its velocity where the wake is not damped."""
        inside = self.radii <= self.grid.sponge * (1 + 1e-12)
        area = 2 * np.pi * self.spacing * self.radii**2 * inside
        area[[0, np.flatnonzero(inside)[-1]]] *= 0.5
        result = np.empty((self.modes, self.grid.rings, self.grid.rings))
        for m, psi in enumerate(self.streamfunctions):
            # Every mode but the mean stands for two of opposite wavenumber.
            scale = np.sqrt(area * (1 if m == 0 else 2)) / self.radii
            both = np.vstack([m * psi, self._difference @ psi]) * np.tile(scale, 2)[:, None]
            result[m] = np.linalg.qr(both, mode="r")
        return result

    def norm(self, modes):
        """L2 norm of the velocity that belongs to this vorticity, without the free stream."""
        scaled = apply(self.energy_factors, modes)
        return np.sqrt(np.sum(np.abs(scaled) ** 2, axis=(-2, -1)))

    def forces(self, modes, reynolds):
        """Drag and lift coefficients. The Reynolds number has the shape of the runs."""
        total = sum(wall_forces(modes, reynolds, self.spacing))
        return total.imag, total.real
