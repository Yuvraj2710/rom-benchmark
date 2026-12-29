"""Search, training and test of the FNO for the cylinder flow. docs/cylinder_fno.md has the rules."""

from dataclasses import asdict, replace

import numpy as np
import torch

from rom_benchmark.benchmark import SEED
from rom_benchmark.cylinder_data import DATA, SAVES, STORED, load_split
from rom_benchmark.cylinder_evaluation import LAST, TEST_SPLITS, evaluate, score
from rom_benchmark.cylinder_fields import move, to_modes
from rom_benchmark.cylinder_fno import GRID, Config, Stepper, coarsen, predict, train
from rom_benchmark.datasets import checksum
from rom_benchmark.results import REPO, provenance, read_results, write_results
from rom_benchmark.training import default_device
from rom_benchmark.tuning import BUDGET

FOLDER = DATA / "cylinder_fno"
SEEDS = range(2042, 2047)  # not used by any other training
BASE = Config(width=24, modes=16, radial_modes=16, layers=4, rate=2e-3, epochs=8, saves_per_call=5)
# Trainings of a first search, stopped because its networks blew up.
STOPPED = REPO / "results/cylinder_fno_stopped.json"
# One setting after the other. Each keeps the best value found, with all others as they are then.
STAGES = (
    ("rate", (1e-3, 4e-3)),
    ("saves_per_call", (2, 10)),
    ("width", (16, 40)),
    ("modes", (12, 24)),
    ("radial_modes", (10, 32)),
    ("layers", (3, 5)),
    ("calls_per_example", (2, 3)),
    ("epochs", (16, 32)),
)
# After these, the rate is tried once more, relative to the chosen one.
LAST_RATES = (0.5, 2.0)


def search(run):
    """run(config) returns the score, infinity for a failure. The earlier trial wins a tie."""
    best, lowest = BASE, run(BASE)

    def stage(configs):
        nonlocal best, lowest
        for config in configs:
            value = run(config)
            if value < lowest:
                best, lowest = config, value

    for name, values in STAGES:
        stage([replace(best, **{name: value}) for value in values])
    stage([replace(best, rate=best.rate * factor) for factor in LAST_RATES])
    return best


def load_training():
    """Vorticity [run, saved time, ring, angle] on the grid of the network, and Re[run]."""
    vorticity, reynolds = load_split("train")
    return np.array([coarsen(run[: LAST + 1]) for run in vorticity]).astype(np.float32), reynolds


def save(stepper, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({name: value.cpu() for name, value in stepper.state_dict().items()}, path)


def load(config, path, device=None):
    weights = torch.load(path, weights_only=True)
    empty = np.zeros((GRID.rings, GRID.angles)), np.ones(GRID.rings), np.ones((config.saves_per_call, GRID.rings))
    stepper = Stepper(config, *empty)
    stepper.load_state_dict(weights)
    return stepper.to(device or default_device())


def predictor(stepper, saves=SAVES):
    def predictions(field, reynolds):
        fields = predict(stepper, coarsen(field)[None], [reynolds], saves)[0]
        with np.errstate(invalid="ignore", over="ignore"):
            finite = np.all(np.isfinite(fields), axis=(1, 2), keepdims=True)
            moved = to_modes(move(np.where(finite, fields, 0.0), GRID, STORED))
        return np.where(finite, moved, np.nan)

    return predictions


def train_once(data, config, seed, folder, device=None):
    """Record of one training, read from its file if it was finished before."""
    path = folder / "record.json"
    if path.exists():
        record = read_results(path)["data"]
        if record["training"]["config"] != asdict(config) or record["training"]["seed"] != seed:
            raise ValueError(f"{path} belongs to another training")
        return record
    stepper, training = train(*data, config, seed, device)
    save(stepper, folder / "weights.pt")
    # One thread, because the GPU serves one prediction at a time.
    record = {
        "training": training, "score": score(predictor(stepper, LAST), threads=1),
        "sha256": checksum(folder / "weights.pt"), "git": provenance(SEED)["git"],
    }  # fmt: skip
    write_results(path, record, seed=seed)
    return record


def run_search(folder=FOLDER / "search", device=None):
    data, records = load_training(), []

    def run(config):
        if len(records) >= BUDGET:
            raise RuntimeError(f"the budget of {BUDGET} configurations is used up")
        record = train_once(data, config, SEED, folder / f"trial_{len(records) + 1:02}", device)
        records.append(record)
        print(len(records), config, record["score"], f"{record['training']['seconds']:.0f} s", flush=True)
        return np.inf if record["score"] is None else record["score"]

    chosen = search(run)
    return {"budget": BUDGET, "chosen": asdict(chosen), "trials": records}


def train_final(config, folder=FOLDER / "final", device=None):
    data, runs = load_training(), []
    for seed in SEEDS:
        runs.append(train_once(data, config, seed, folder / f"seed_{seed}", device))
        print(seed, runs[-1]["score"], flush=True)
    return {"runs": runs}


def final_test(runs, folder=FOLDER / "final", device=None):
    """Errors of every seed, and of the exact fields on the grid of the network."""
    splits = {name: {"seeds": []} for name in TEST_SPLITS}
    for run in runs:
        path = folder / f"seed_{run['training']['seed']}" / "weights.pt"
        if checksum(path) != run["sha256"]:
            raise ValueError(f"{path} does not hold the recorded weights")
        predictions = predictor(load(Config(**run["training"]["config"]), path, device))
        for name in TEST_SPLITS:
            splits[name]["seeds"].append(evaluate(name, predictions, threads=1))
    for name in TEST_SPLITS:
        splits[name]["grid"] = evaluate(
            name, lambda run, _: to_modes(move(coarsen(run), GRID, STORED)), seen=SAVES
        )
    return {"seeds": [run["training"]["seed"] for run in runs], "splits": splits}
