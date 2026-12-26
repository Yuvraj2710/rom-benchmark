"""Train the chosen FNO with several seeds and measure each on the test splits."""

import os
from pathlib import Path

import numpy as np
import torch

from rom_benchmark.benchmark import SEED
from rom_benchmark.datasets import DATA, checksum, load_split, times
from rom_benchmark.evaluation import LAST, TEST_SPLITS, measure
from rom_benchmark.fno import FNO
from rom_benchmark.metrics import relative_l2
from rom_benchmark.projection import by_window
from rom_benchmark.training import (
    Config, Stepper, coarsen, default_device, predict, refine, train,
)  # fmt: skip

# None of these is the seed used for tuning, whose score helped to win the choice.
SEEDS = tuple(range(SEED + 1, SEED + 6))
WEIGHTS = DATA / "fno"


def _path(folder, seed):
    return Path(folder) / f"seed_{seed}.pt"


def train_seeds(config, u, nu, seeds=SEEDS, folder=WEIGHTS, device=None):
    """Train once per seed, keep the weights in a file and return the records."""
    Path(folder).mkdir(parents=True, exist_ok=True)
    u = np.array(u[:, : LAST + 1])
    runs = []
    for seed in seeds:
        before = os.getloadavg()[0]
        stepper, record = train(u, nu, config, seed, device)
        torch.save(stepper.state_dict(), _path(folder, seed))
        load = {"before": before, "after": os.getloadavg()[0]}
        # A GPU need not repeat a training exactly, so the checksum, not the
        # seed, says which weights the test errors belong to.
        runs.append({**record, "sha256": checksum(_path(folder, seed)), "load_average": load})
        print(f"seed {seed}: {record['seconds']:.0f} s", flush=True)
    return runs


def load_stepper(run, folder=WEIGHTS, device=None):
    """The trained model that a record describes, refusing any other file."""
    path = _path(folder, run["seed"])
    if checksum(path) != run["sha256"]:
        raise ValueError(f"{path} is not the file that was recorded")
    config = Config(**run["config"])
    stepper = Stepper(FNO(config.width, config.modes, config.layers), 1.0)
    stepper.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return stepper.to(device or default_device())


def evaluate(runs, folder=WEIGHTS, device=None):
    """Test errors of every seed, and the error of the grid the FNO works on."""
    splits = {}
    for name in TEST_SPLITS:
        u, nu = load_split(name)
        u = np.asarray(u)
        splits[name] = {
            "fno": [
                measure(predict(load_stepper(run, folder, device), u[:, 0], nu), u) for run in runs
            ],
            "grid": by_window(relative_l2(refine(coarsen(u), u.shape[-1]), u)),
        }
    return {
        "seeds": [run["seed"] for run in runs],
        "weights": [run["sha256"] for run in runs],
        "times": times().tolist(),
        "splits": splits,
    }
