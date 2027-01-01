"""Generate, check and load the datasets of the cylinder flow.

docs/cylinder_datasets.md explains the settings.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from rom_benchmark.cylinder import Grid, History, disturbance, shedding, solve
from rom_benchmark.cylinder_design import BELOW_3D, TRAINED, initial_field, settled_field
from rom_benchmark.cylinder_fields import Flow, move, to_modes
from rom_benchmark.datasets import DATA, checksum, viscosities
from rom_benchmark.results import REPO

MANIFEST = REPO / "results/cylinder_manifest.json"
NEW_MANIFEST = REPO / "results/cylinder_manifest_new.json"
GRID = Grid(192, 281)
# The solver keeps no mode above 63, so this many angles hold its fields without loss.
STORED = Grid(128, 281)
DT = 0.005
T = 50.0  # training horizon; every run continues to 2T
SAVE_EVERY = 0.4
SAVES = round(2 * T / SAVE_EVERY)

# Runs with the same stream and index start from the same field, so the two test
# splits differ in the Reynolds number alone.
SPLITS = {
    "train": {"count": 64, "reynolds": TRAINED, "stream": 0},
    "validation": {"count": 16, "reynolds": TRAINED, "stream": 1},
    "test_interpolation": {"count": 32, "reynolds": TRAINED, "stream": 2},
    "test_extrapolation": {"count": 32, "reynolds": (TRAINED[1], BELOW_3D), "stream": 2},
    # Made after v1.2.0 to check its statements. Midpoints would repeat the Reynolds
    # numbers of the training runs, so these lie a quarter into each interval.
    "new_test_interpolation": {"count": 64, "reynolds": TRAINED, "stream": 3, "offset": 0.25},
    "new_test_extrapolation": {
        "count": 64, "reynolds": (TRAINED[1], BELOW_3D), "stream": 3, "offset": 0.25,
    },
}  # fmt: skip
NEW = tuple(name for name in SPLITS if name.startswith("new_"))
FIRST = tuple(name for name in SPLITS if name not in NEW)


def reynolds_numbers(name):
    split = SPLITS[name]
    low, high = split["reynolds"]
    shift = (split.get("offset", 0.5) - 0.5) * (high - low) / split["count"]
    return viscosities(split["count"], split["reynolds"]) + shift


def times():
    return np.arange(SAVES + 1) * SAVE_EVERY


def paths(name, folder=DATA):
    return Path(folder, f"cylinder_{name}.npy"), Path(folder, f"cylinder_{name}_re.npy")


def generate_split(name, folder=DATA, count=None, grid=GRID, stored=STORED, dt=DT, saves=SAVES, threads=4):  # fmt: skip
    """Write the vorticity [run, time, ring, angle] and the Reynolds numbers."""
    reynolds = reynolds_numbers(name)[:count]
    fields, numbers = paths(name, folder)
    Path(folder).mkdir(parents=True, exist_ok=True)
    np.save(numbers, reynolds)
    shape = (len(reynolds), saves + 1, stored.rings, stored.angles)
    target = np.lib.format.open_memmap(fields, mode="w+", dtype="<f8", shape=shape)
    settled_field(grid, dt)  # computed once here and not by several threads

    def run(i):
        start = initial_field(grid, dt, SPLITS[name]["stream"], i)
        fields = solve(grid, reynolds[i], dt, saves * SAVE_EVERY, SAVE_EVERY, start, 1).fields
        target[i] = move(fields, grid, stored)

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(run, range(len(reynolds))))
    target.flush()


def load_split(name, folder=DATA):
    """Vorticity [run, time, ring, angle] without loading it into memory, and Re[run]."""
    fields, numbers = paths(name, folder)
    return np.load(fields, mmap_mode="r"), np.load(numbers)


def sample(field):
    """A few values of a field, to compare platforms."""
    return field[:: field.shape[0] // 8, :: field.shape[1] // 8].ravel().tolist()


def probe():
    """A few values after a short run, quick enough to compare on every platform."""
    return sample(solve(GRID, 100, DT, 2, 2, disturbance(GRID)).last)


def summary(vorticity, reynolds):
    """Shedding on (T, 2T] of every run, and how well the fluid sticks to the wall."""
    flow = Flow(STORED)
    shed, slip = [], 0.0
    for run, number in zip(vorticity, reynolds):
        modes = to_modes(run)
        drag, lift = flow.forces(modes, number)
        shed.append(shedding(History(times(), drag, lift, None, None), T))
        slip = max(slip, float(np.max(np.abs(flow.velocity(modes)[1][:, 0, 1:]))))
    keys = ("strouhal", "drag", "lift", "drift")
    return {**{key: [run[key] for run in shed] for key in keys}, "largest_slip": slip}


def describe(folder=DATA, names=FIRST):
    splits = {}
    for name in names:
        split = SPLITS[name]
        vorticity, reynolds = load_split(name, folder)
        splits[name] = {
            **split,
            "reynolds": list(split["reynolds"]),
            "shape": list(vorticity.shape),
            "sha256": {path.name: checksum(path) for path in paths(name, folder)},
            "fingerprint": sample(np.asarray(vorticity[0, -1])),
            "summary": summary(vorticity, reynolds),
        }
    return {"probe": probe(), "splits": splits}


def compare(description, recorded):
    """Differences from the recorded datasets: identical bytes, and largest error."""

    def largest(new, old):
        return float(np.max(np.abs(np.subtract(new, old))))

    result = {"probe": {"largest_difference": largest(description["probe"], recorded["probe"])}}
    for name, new in description["splits"].items():
        old = recorded["splits"][name]
        result[name] = {
            "identical": new["sha256"] == old["sha256"],
            "largest_difference": largest(new["fingerprint"], old["fingerprint"]),
        }
    return result
