"""Generate, check and load the datasets."""

import hashlib
import os
from pathlib import Path

import numpy as np

from rom_benchmark.benchmark import (
    DT, POINTS, SAVE_EVERY, SEED, SPLITS, STORED_POINTS, T,
)  # fmt: skip
from rom_benchmark.burgers import run_program
from rom_benchmark.results import REPO

DATA = REPO / "data"
MANIFEST = REPO / "results/dataset_manifest.json"
SAVES = round(2 * T / SAVE_EVERY)
# How far a dataset made on another platform may be from the recorded one. Far
# below the solver error, far above accumulated round-off.
PLATFORM_TOLERANCE = 1e-10


def viscosities(count, nu):
    """Midpoints of equal intervals: even coverage, and never the end values."""
    low, high = nu
    return low + (np.arange(count) + 0.5) / count * (high - low)


def times():
    return np.arange(SAVES + 1) * SAVE_EVERY


def generate_split(name, folder, count=None, threads=None):
    """Write <name>.npy and <name>_nu.npy. A count takes only the first runs."""
    split = SPLITS[name]
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    nu = viscosities(split["count"], split["nu"])[:count]
    np.save(folder / f"{name}_nu.npy", nu[np.newaxis, :])
    run_program(
        "generate_split", folder / f"{name}_nu.npy", folder / f"{name}.npy",
        SEED, split["field_split"], POINTS, POINTS // STORED_POINTS, repr(DT),
        round(SAVE_EVERY / DT), SAVES, threads or min(4, os.cpu_count()),
    )  # fmt: skip


def load_split(name, folder=DATA):
    """Fields u[run, time, x] without loading them into memory, and nu[run]."""
    folder = Path(folder)
    u = np.load(folder / f"{name}.npy", mmap_mode="r")
    nu = np.load(folder / f"{name}_nu.npy")[0]
    return u.reshape(len(nu), SAVES + 1, STORED_POINTS), nu


def checksum(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def fingerprint(u):
    """A few values of the first run at 2T, where differences have grown most."""
    return u[0, -1, :: STORED_POINTS // 32].tolist()


def sanity(u):
    """Properties that every exact solution has, measured on the stored data."""
    energy = np.mean(np.square(u), axis=2)
    return {
        "max_abs_value": float(np.max(np.abs(u))),
        "max_abs_mean": float(np.max(np.abs(np.mean(u, axis=2)))),
        "max_relative_energy_change_per_save": float(np.max(energy[:, 1:] / energy[:, :-1] - 1)),
    }


def describe(folder=DATA):
    description = {}
    for name, split in SPLITS.items():
        u, _ = load_split(name, folder)
        description[name] = {
            **split,
            "nu": list(split["nu"]),
            "shape": list(u.shape),
            "sha256": {f: checksum(Path(folder, f)) for f in (f"{name}.npy", f"{name}_nu.npy")},
            "fingerprint": fingerprint(u),
            "sanity": sanity(u),
        }
    return description


def compare(description, recorded):
    """Differences from the recorded datasets: identical bytes, and largest error."""
    return {
        name: {
            "identical": new["sha256"] == recorded[name]["sha256"],
            "largest_difference": float(
                np.max(np.abs(np.subtract(new["fingerprint"], recorded[name]["fingerprint"])))
            ),
        }
        for name, new in description.items()
    }
