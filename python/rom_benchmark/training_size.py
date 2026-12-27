"""Error on validation data against the number of training runs (docs/training_size.md)."""

from dataclasses import replace

import numpy as np

from rom_benchmark.datasets import DATA, load_split
from rom_benchmark.evaluation import LAST, PodGalerkin
from rom_benchmark.fno_evaluation import SEEDS, load_stepper, train_seeds
from rom_benchmark.fno_evaluation import WEIGHTS as FULL_WEIGHTS
from rom_benchmark.metrics import relative_l2, summarize
from rom_benchmark.pod import project
from rom_benchmark.results import provenance, read_results, write_results
from rom_benchmark.training import Config, predict

SIZES = (32, 64, 128)
# Each draw has its own training runs and, for the FNO, its own seed.
DRAWS = SEEDS[:3]
WEIGHTS = DATA / "fno_training_size"


def subset(nu, count, draw):
    """Indices of count runs: one at random from each group of neighbouring viscosities."""
    if len(nu) % count:
        raise ValueError(f"cannot split {len(nu)} runs into {count} equal groups")
    groups = np.argsort(nu).reshape(count, -1)
    picks = np.random.default_rng([draw, count]).integers(groups.shape[1], size=count)
    return np.sort(groups[np.arange(count), picks])


def same_steps(config, count, total):
    """The configuration with as many optimizer steps as it takes on all runs."""
    if config.epochs * total % count:
        raise ValueError(f"{count} runs cannot give the same number of steps")
    return replace(config, epochs=config.epochs * total // count)


def train_part(config, u, nu, count, draw, folder=WEIGHTS, device=None):
    """Train the FNO on one subset, or take the training from an earlier start."""
    runs = subset(nu, count, draw)
    config = same_steps(config, count, len(nu))
    folder = folder / f"runs_{count}"
    path = folder / f"seed_{draw}.json"
    if path.exists():
        record = read_results(path)["data"]
        if record["runs"] != runs.tolist() or Config(**record["config"]) != config:
            raise ValueError(f"{path} belongs to another training")
        return record
    record = train_seeds(config, u[runs], nu[runs], [draw], folder, device)[0]
    # The trainings may be spread over several starts, so each keeps its own source version.
    record |= {"runs": runs.tolist(), "git": provenance(draw)["git"]}
    write_results(path, record, seed=draw)
    return record


def errors(prediction, u):
    """Statistics over runs of the error averaged over (0, T], as in the tuning score."""
    return summarize(np.mean(relative_l2(prediction[:, 1:], u[:, 1:]), axis=1))


def linear_errors(config, seen, u, nu):
    """POD-Galerkin with the basis of the runs in seen, and the projection onto it."""
    method = PodGalerkin(seen)
    basis = method.model(config["rank"]).basis
    return {
        "pod_galerkin": errors(method.predict(u[:, 0], nu, config, LAST), u),
        "projection": errors(project(u, basis), u),
    }


def fno_errors(record, folder, u, nu, device=None):
    return errors(predict(load_stepper(record, folder, device), u[:, 0], nu, LAST), u)


def study(chosen, full, folder=WEIGHTS, full_folder=FULL_WEIGHTS, sizes=SIZES, device=None):
    """Errors for every size. full lists the FNO trainings on all runs, which exist already."""
    train_u, train_nu = load_split("train")
    u, nu = load_split("validation")
    # Cut before anything else, so that no later time can leak in.
    u = np.array(u[:, : LAST + 1])
    config, total = Config(**chosen["fno"]), len(train_nu)
    parts = {
        count: [train_part(config, train_u, train_nu, count, draw, folder, device) for draw in DRAWS]
        for count in sizes
    }
    result = {}
    for count, records in parts.items():
        result[count] = {
            "linear": [
                linear_errors(chosen["pod_galerkin"], train_u[r["runs"]], u, nu) for r in records
            ],
            "fno": [fno_errors(r, folder / f"runs_{count}", u, nu, device) for r in records],
        }
    result[total] = {
        # All runs give a single basis, so there is nothing to draw.
        "linear": [linear_errors(chosen["pod_galerkin"], train_u, u, nu)],
        "fno": [fno_errors(r, full_folder, u, nu, device) for r in full if r["seed"] in DRAWS],
    }
    return {"chosen": chosen, "draws": list(DRAWS), "trainings": parts, "errors": result}
