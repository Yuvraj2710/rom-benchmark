"""POD-Galerkin: projection of Burgers onto a basis, done once per rank."""

import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rom_benchmark.burgers import run_program
from rom_benchmark.metrics import derivative
from rom_benchmark.pod import low_pass


@dataclass(frozen=True)
class ReducedModel:
    """da/dt = -nu rates * a + quadratic @ pairs(a), with u = basis @ a.

    The size of the full problem appears only in the basis, which the online
    phase does not use.
    """

    basis: np.ndarray  # (points, rank), orthonormal columns
    rates: np.ndarray  # (rank,), not negative
    quadratic: np.ndarray  # (rank, rank (rank + 1) / 2)

    @property
    def rank(self):
        return len(self.rates)


def pairs(a):
    """Products a_j a_k for j <= k, ordered (0,0), (0,1), .., (1,1), (1,2), .."""
    j, k = np.triu_indices(a.shape[-1])
    return a[..., j] * a[..., k]


def assemble(modes):
    """Reduced model on the span of the given orthonormal modes (columns)."""
    # Rounding leaves traces above the cutoff in modes with small singular
    # values. Removing them makes the products below free of aliasing.
    basis = np.linalg.qr(low_pass(modes.T).T)[0]

    # Within the same subspace, choose the basis in which diffusion is diagonal.
    # The model is unchanged, and diffusion can be integrated exactly online,
    # as in the full solver.
    slopes = derivative(basis.T).T
    rates, rotation = np.linalg.eigh(slopes.T @ slopes)
    basis, slopes = basis @ rotation, slopes @ rotation

    # Integration by parts moves the derivative of -(u^2 / 2)_x onto the test
    # mode, where it is exact. The matrix is symmetric in (j, k), so each pair
    # is stored once and counted twice when j != k.
    j, k = np.triu_indices(basis.shape[1])
    products = basis[:, j] * basis[:, k] * np.where(j == k, 0.5, 1.0)
    return ReducedModel(basis, np.maximum(rates, 0.0), slopes.T @ products)


def eddy_damping(model, strength):
    """Extra decay of each mode from an artificial viscosity.

    The viscosity grows from near zero for the smoothest mode to the given
    strength for the roughest one. It stands in for the transfer of energy to
    the modes that were cut off.
    """
    return strength * model.rates**2 / model.rates[-1]


def solve_reduced(model, initial, nu, dt, steps_per_save, saves, damping=None):
    """States a[run, time, mode] from the C++ solver, for fields initial[run, x].

    A run that blows up holds NaN from that time on.
    """
    with tempfile.TemporaryDirectory() as folder:
        names = ("rates", "quadratic", "damping", "initial", "nu", "states")
        files = {name: Path(folder, f"{name}.npy") for name in names}
        np.save(files["rates"], model.rates[np.newaxis, :])
        damping = np.zeros(model.rank) if damping is None else damping
        np.save(files["damping"], damping[np.newaxis, :])
        # Written row by row, as docs/data_format.md asks.
        np.save(files["quadratic"], np.ascontiguousarray(model.quadratic))
        np.save(files["initial"], np.ascontiguousarray(initial @ model.basis))
        np.save(files["nu"], np.asarray(nu, dtype="<f8")[np.newaxis, :])
        run_program("reduced_solve", *files.values(), repr(float(dt)), steps_per_save, saves)
        return np.load(files["states"]).reshape(len(initial), saves + 1, model.rank)
