"""Exact dynamic mode decomposition of a single run.

Follows Tu, Rowley, Luchtenburg, Brunton and Kutz, "On dynamic mode
decomposition: theory and applications" (2014).
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LinearModel:
    """u at saved time n is the real part of modes @ (eigenvalues**n * amplitudes)."""

    modes: np.ndarray  # (points, rank), complex
    eigenvalues: np.ndarray  # (rank,), one step of the saved times
    amplitudes: np.ndarray  # (rank,)

    def predict(self, steps):
        """Fields (len(steps), points) at the given numbers of saved steps.

        A growing eigenvalue can overflow. The metrics count such a run as
        broken, so the warning is not needed.
        """
        with np.errstate(over="ignore", invalid="ignore"):
            powers = self.eigenvalues ** np.asarray(steps)[:, np.newaxis]
            return ((powers * self.amplitudes) @ self.modes.T).real


def fit(snapshots, rank):
    """Best linear map from each snapshot (row) to the next, at a given rank."""
    before, after = snapshots[:-1].T, snapshots[1:].T
    left, values, right = np.linalg.svd(before, full_matrices=False)
    if not 1 <= rank <= len(values):
        raise ValueError(f"rank must be between 1 and {len(values)}")
    left, values, right = left[:, :rank], values[:rank], right[:rank]
    # The map applied to the leading left vectors, without forming the map.
    image = after @ right.T / values
    eigenvalues, vectors = np.linalg.eig(left.T @ image)
    modes = image @ vectors
    amplitudes = np.linalg.lstsq(modes, snapshots[0].astype(complex), rcond=None)[0]
    return LinearModel(modes, eigenvalues, amplitudes)
