"""DMD of one run of the cylinder flow, continued in time."""

import numpy as np

from rom_benchmark.cylinder_galerkin import energy_coordinates
from rom_benchmark.dmd import fit


def forecast(flow, seen, rank, start, steps):
    """Vorticity modes at saved times counted from the first of seen[time, ring, wavenumber].

    Only the part of the run from index start on is fitted. The snapshots are
    compared in the energy of the velocity, as for POD.
    """
    window = seen[start:]
    if rank > len(window) - 1:
        raise ValueError(f"rank {rank} needs more than {len(window)} snapshots")
    # All fields stay in the span of the snapshots, so an orthonormal basis of
    # these gives the same model as the full fields.
    values, vectors = np.linalg.eigh(_products(flow, window))
    kept = values > 1e-14 * values[-1]
    scale = np.sqrt(values[kept])
    states = vectors[:, kept] * scale  # one row per snapshot
    predicted = fit(states, rank).predict(np.asarray(steps) - start)
    combine = (vectors[:, kept] / scale) @ predicted.T
    with np.errstate(invalid="ignore", over="ignore"):
        return np.tensordot(combine.T, window, axes=1)


def _products(flow, window):
    vectors = energy_coordinates(flow, window)
    return vectors @ vectors.T
