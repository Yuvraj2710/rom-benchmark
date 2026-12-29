"""Final training and test of the learned correction (docs/learned_correction.md)."""

from dataclasses import asdict

import numpy as np
import torch

from rom_benchmark.benchmark import SEED
from rom_benchmark.coarse import predict_coarse
from rom_benchmark.cost import NU
from rom_benchmark.datasets import DATA, checksum, load_split
from rom_benchmark.evaluation import measure
from rom_benchmark.fno_search import load_data
from rom_benchmark.learned_correction import (
    PLAIN, Config, Correction, filter_rows, formula_rows, solve_corrected, train,
)  # fmt: skip
from rom_benchmark.results import provenance, read_results, write_results
from rom_benchmark.retest import NEW

# The seeds before these were used for tuning and for the two series of FNO trainings.
SEEDS = tuple(range(SEED + 11, SEED + 16))
WEIGHTS = DATA / "correction_final"


def chosen(search):
    if search["chosen"] is None:
        raise ValueError("the search chose no correction inside the solver")
    return Config(**search["chosen"])


def train_seed(job):
    """One training, from its files if it is finished. job is (config, seed, folder)."""
    config, seed, folder = job
    path = folder / f"seed_{seed}.json"
    if path.exists():
        record = read_results(path)["data"]
        if record["config"] != asdict(config) or record["seed"] != seed:
            raise ValueError(f"{path} belongs to another training")
        return record
    # Several trainings run at once, each on one core.
    torch.set_num_threads(1)
    u, nu = load_data()["all"][0]
    correction, record = train(u, nu, config, seed)
    weights = path.with_suffix(".pt")
    torch.save(correction.state_dict(), weights)
    record |= {"sha256": checksum(weights), "runs_fitted": len(nu), "git": provenance(seed)["git"]}
    write_results(path, record, seed=seed)
    return record


def load_correction(run, folder=WEIGHTS):
    """The trained correction that a record describes, refusing any other file."""
    path = folder / f"seed_{run['seed']}.pt"
    if checksum(path) != run["sha256"]:
        raise ValueError(f"{path} is not the file that was recorded")
    correction = Correction(Config(**run["config"]))
    correction.load_state_dict(torch.load(path, weights_only=True))
    return correction


def train_all(config, run_all, seeds=SEEDS, folder=WEIGHTS):
    """All seeds, and the filters of the first one at the viscosity of the timings.

    The hosted machines that measure the time do not have the weights.
    """
    folder.mkdir(parents=True, exist_ok=True)
    runs = list(run_all(train_seed, [(config, seed, folder) for seed in seeds]))
    filters = filter_rows(load_correction(runs[0], folder), NU)[0]
    return {"runs": runs, "timing": {"nu": NU, "seed": runs[0]["seed"], "filters": filters.tolist()}}


def evaluate(runs, folder=WEIGHTS):
    """Errors of every seed and of all controls on the new test splits."""
    corrections = [load_correction(run, folder) for run in runs]
    splits = {}
    for name in NEW.values():
        u, nu = load_split(name)
        u = np.asarray(u)
        initial = u[:, 0]

        def errors(prediction):
            return measure(prediction, u)["windows"]

        splits[name] = {
            "learned": [errors(solve_corrected(filter_rows(c, nu), initial, nu)) for c in corrections],
            "formula": errors(solve_corrected(formula_rows(nu), initial, nu)),
            "plain": {
                str(n): errors(predict_coarse(initial, nu, {"points": n, "steps_per_save": 1}))
                for n in PLAIN
            },
        }
    return {
        "seeds": [run["seed"] for run in runs],
        "weights": [run["sha256"] for run in runs],
        "splits": splits,
    }


def evaluate_once(runs, path, folder=WEIGHTS):
    if path.exists():
        raise FileExistsError(f"{path} exists, and the new test splits are used only once")
    write_results(path, evaluate(runs, folder), seed=SEED)
