"""How well a linear subspace of a given rank can represent each split."""

import numpy as np

from rom_benchmark.benchmark import SAVE_EVERY, T
from rom_benchmark.datasets import load_split, times
from rom_benchmark.metrics import relative_l2, summarize
from rom_benchmark.pod import fourier_basis, pod, project, rank_for_energy, training_snapshots

RANKS = [11, 21, 41, 61, 81, 101, 121, 161]
SPLIT_NAMES = ("validation", "test_interpolation", "test_extrapolation")
MISSING_ENERGY = [1e-2, 1e-4, 1e-6, 1e-8]


def windows():
    """Saved times in [0, T] and in (T, 2T]."""
    last = round(T / SAVE_EVERY)
    return {"[0, T]": slice(0, last + 1), "(T, 2T]": slice(last + 1, None)}


def by_window(errors):
    """Statistics over runs of the error averaged over each time window."""
    return {name: summarize(np.mean(errors[:, part], axis=1)) for name, part in windows().items()}


def projection_study():
    modes, values = pod(training_snapshots(load_split("train")[0]))
    points = modes.shape[0]
    study = {
        "ranks": RANKS,
        "singular_values": values.tolist(),
        "rank_for_missing_energy": [[m, rank_for_energy(values, m)] for m in MISSING_ENERGY],
        "times": times().tolist(),
        "errors": {},
    }
    for name in SPLIT_NAMES:
        u = np.asarray(load_split(name)[0])
        study["errors"][name] = {
            label: [by_window(relative_l2(project(u, make(r)), u)) for r in RANKS]
            for label, make in (
                ("pod", lambda r: modes[:, :r]),
                ("fourier", lambda r: fourier_basis(points, r)),
            )
        }
    return study
