"""POD-Galerkin for the cylinder flow. docs/cylinder_linear.md explains the method.

The state is the vorticity, as modes [ring, wavenumber]. The basis is orthonormal
in the energy of the velocity where the wake is not damped.
"""

import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from rom_benchmark.burgers import run_program
from rom_benchmark.cylinder_fields import apply, to_fields

SPONGE_STRENGTH = 2.0  # as in cpp/src/cylinder.cpp


@dataclass(frozen=True)
class Basis:
    mean: np.ndarray  # [ring, wavenumber]
    modes: np.ndarray  # [rank, ring, wavenumber]
    values: np.ndarray  # all singular values

    def cut(self, rank):
        return replace(self, modes=self.modes[:rank])

    def expand(self, states):
        """Vorticity modes [..., ring, wavenumber] of states [..., rank]."""
        shape = self.mean.shape
        with np.errstate(invalid="ignore", over="ignore"):
            flat = states @ self.modes.reshape(len(self.modes), -1).view(float)
        return self.mean + flat.view(complex).reshape(*states.shape[:-1], *shape)


def energy_coordinates(flow, modes):
    """Real vectors whose Euclidean norm is the norm of the velocity."""
    scaled = apply(flow.energy_factors, modes)
    return np.ascontiguousarray(scaled).reshape(*modes.shape[:-2], -1).view(float)


def pod(flow, runs, rank):
    """Basis of all snapshots of the runs [time, ring, wavenumber].

    The snapshots are weighted equally. The runs are gone through three times
    and never held in memory together.
    """
    total, count = 0, 0
    for run in runs:
        total, count = total + run.sum(axis=0), count + len(run)
    mean = total / count
    vectors = np.concatenate([energy_coordinates(flow, run - mean) for run in runs])
    # Fewer snapshots than unknowns, so the products between snapshots are cheaper.
    squares, right = np.linalg.eigh(vectors @ vectors.T)
    del vectors
    values = np.sqrt(np.maximum(squares[::-1], 0))
    weights = right[:, ::-1][:, :rank] / values[:rank]
    modes, start = 0, 0
    for run in runs:
        part = weights[start : start + len(run)]
        modes = modes + np.tensordot(part.T, run - mean, axes=1)
        start += len(run)
    return Basis(mean, modes, values)


def project(flow, basis, modes):
    """States of the closest fields in the span of the basis."""
    axes = energy_coordinates(flow, basis.modes)
    return energy_coordinates(flow, modes - basis.mean) @ axes.T


@dataclass(frozen=True)
class ReducedModel:
    """da/dt = constant + linear a + quadratic (a_j a_k), each affine in 1 / Re."""

    constant: np.ndarray  # [2, rank]: without and with the factor 1 / Re
    linear: np.ndarray  # [2, rank, rank]
    quadratic: np.ndarray  # [rank, rank, rank]


def quadrature(count, spacing):
    """Weights of fourth order on equidistant points."""
    weights = np.full(count, spacing)
    ends = np.array([9, 28, 23]) / 24 * spacing
    weights[:3], weights[-3:] = ends, ends[::-1]
    return weights


def assemble(flow, basis):
    """Test the vorticity equation with the streamfunction of every mode.

    These and their normal derivatives vanish at the wall. So the unknown
    production of vorticity there drops out, as the pressure would.
    """
    angles = 3 * (flow.modes - 1)  # products of three kept modes are integrated exactly
    fields = np.concatenate([basis.mean[None], basis.modes])
    psi = apply(flow.streamfunctions, fields)
    psi[0, :, 1] -= 0.5j * flow._free
    along = to_fields(1j * np.arange(flow.modes) * psi, angles)
    across = to_fields(np.einsum("ij,njm->nim", flow._difference, psi), angles)
    psi, vorticity = to_fields(psi, angles), to_fields(fields, angles)
    area = (quadrature(len(flow.radii), flow.spacing) * 2 * np.pi / angles)[:, None]
    metric = area * flow.radii[:, None] ** 2
    ramp = np.clip((flow.radii - flow.grid.sponge) / (flow.grid.outer - flow.grid.sponge), 0, None)
    sponge = SPONGE_STRENGTH * ramp[:, None] ** 2

    def inner(a, b, weight):
        return (a * weight).reshape(len(a), -1) @ b.reshape(len(b), -1).T

    mass = inner(psi[1:], vorticity[1:], metric)
    damped = -inner(psi[1:], vorticity, metric * sponge)
    diffused = -inner(vorticity[1:], vorticity, metric)
    count = len(fields)
    convected = np.empty((count - 1, count, count))
    for i in range(1, count):
        flux = across[i] * along - along[i] * across
        convected[i - 1] = inner(flux, vorticity, area)
    solve = np.linalg.solve
    constant = np.stack([solve(mass, damped[:, 0] + convected[:, 0, 0]), solve(mass, diffused[:, 0])])
    linear = np.stack([
        solve(mass, damped[:, 1:] + convected[:, 0, 1:] + convected[:, 1:, 0]), solve(mass, diffused[:, 1:]),
    ])  # fmt: skip
    quadratic = solve(mass, convected[:, 1:, 1:].reshape(count - 1, -1)).reshape((count - 1,) * 3)
    return ReducedModel(constant, linear, 0.5 * (quadratic + quadratic.transpose(0, 2, 1)))



def at_reynolds(model, reynolds):
    """The model as a purely quadratic one [rank + 1, pairs], for the state (1, a).

    The constant first entry turns constants and linear terms into products, so
    the solver of the Burgers model can be used as it is.
    """
    rank = len(model.quadratic)
    full = np.zeros((rank + 1,) * 3)
    full[1:, 0, 0] = model.constant[0] + model.constant[1] / reynolds
    full[1:, 0, 1:] = model.linear[0] + model.linear[1] / reynolds
    full[1:, 1:, 1:] = model.quadratic
    j, k = np.triu_indices(rank + 1)
    # The linear part is stored in one of its two places, the quadratic part in both.
    return full[:, j, k] * np.where((j == k) | (j == 0), 1.0, 2.0)


def eddy_damping(rank, strength):
    """Decay of each mode, from near zero for the first to the strength for the last."""
    return strength * (np.arange(1, rank + 1) / rank) ** 2


def solve_reduced(model, initial, reynolds, damping, dt, steps_per_save, saves):
    """States [time, rank] from the C++ solver. A run that blows up holds NaN from then on."""
    rank = len(initial)
    arrays = {
        "rates": np.zeros((1, rank + 1)), "quadratic": at_reynolds(model, reynolds),
        "damping": np.concatenate([[0.0], eddy_damping(rank, damping)])[None],
        "initial": np.concatenate([[1.0], initial])[None], "nu": np.ones((1, 1)),
    }  # fmt: skip
    with tempfile.TemporaryDirectory() as folder:
        for name, array in arrays.items():
            np.save(Path(folder, f"{name}.npy"), np.ascontiguousarray(array))
        files = [Path(folder, f"{name}.npy") for name in (*arrays, "states")]
        run_program("reduced_solve", *files, repr(float(dt)), steps_per_save, saves)
        return np.load(files[-1])[:, 1:]
