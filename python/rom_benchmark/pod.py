"""Proper orthogonal decomposition: the basis and its best possible error."""

import numpy as np

from rom_benchmark.benchmark import SAVE_EVERY, T


def cutoff(points):
    """Largest wavenumber whose products do not alias, as in the C++ solver."""
    return (points - 1) // 3


def low_pass(u):
    """Remove the modes above the cutoff.

    A basis built from such fields keeps the property of the full solver that
    the convection term neither adds nor removes energy.
    """
    spectrum = np.fft.rfft(u)
    spectrum[..., cutoff(u.shape[-1]) + 1 :] = 0
    return np.fft.irfft(spectrum, n=u.shape[-1])


def training_snapshots(u):
    """All snapshots in [0, T], one per row, from fields u[run, time, x]."""
    window = round(T / SAVE_EVERY) + 1
    return low_pass(np.asarray(u[:, :window]).reshape(-1, u.shape[-1]))


def pod(snapshots):
    """Orthonormal modes (one per column) and singular values, largest first.

    No mean is subtracted. The reduced model then has only a linear and a
    quadratic term, and its convection term conserves energy.
    """
    # The triangular factor has the same singular values and right vectors as
    # the snapshots, and is far smaller when there are more snapshots than points.
    triangle = np.linalg.qr(snapshots, mode="r")
    _, values, modes = np.linalg.svd(triangle, full_matrices=False)
    return modes.T, values


def rank_for_energy(values, missing):
    """Smallest rank that leaves out at most this fraction of the energy."""
    energy = values**2
    # Summed from the small end, so that tiny remainders are not lost.
    remaining = np.append(np.cumsum(energy[::-1])[::-1], 0.0) / np.sum(energy)
    return int(np.argmax(remaining <= missing))


def project(u, basis):
    """Closest field in the span of the basis: the best any model on it can do."""
    return (u @ basis) @ basis.T


def fourier_basis(points, rank):
    """Orthonormal constant, cosines and sines, lowest wavenumbers first."""
    x = 2 * np.pi * np.arange(points) / points
    columns = [np.ones(points)]
    for k in range(1, rank // 2 + 1):
        columns += [np.cos(k * x), np.sin(k * x)]
    basis = np.array(columns[:rank]).T
    return basis / np.linalg.norm(basis, axis=0)
