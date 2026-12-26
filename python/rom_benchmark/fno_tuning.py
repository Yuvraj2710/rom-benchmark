"""Choose the FNO configuration on the validation split (docs/tuning.md)."""

import os

import numpy as np

from rom_benchmark.benchmark import SEED
from rom_benchmark.datasets import load_split
from rom_benchmark.evaluation import LAST
from rom_benchmark.training import Config, predict, train
from rom_benchmark.tuning import BUDGET, Search, score

VALUES = {
    "width": [32, 48, 64],
    "modes": [16, 32, 64],
    "layers": [3, 4, 5],
    "rate": [1e-3, 2e-3, 4e-3],
    "epochs": [25, 50, 100],
}


def configurations():
    """A random design, fixed by the seed, that uses each value about equally often.

    It is drawn before any training, so no result can influence what is tried.
    """
    generator = np.random.default_rng(SEED)
    columns = [generator.permutation(np.resize(v, BUDGET)).tolist() for v in VALUES.values()]
    return [Config(*row) for row in zip(*columns)]


def tune(train_u, train_nu, u, nu, configs, device=None):
    """Train every configuration once with the same seed and score its rollout."""
    # Cut before anything else, so that no later time can leak into tuning.
    train_u, u = (np.array(fields[:, : LAST + 1]) for fields in (train_u, u))
    runs = []

    def evaluate(config):
        stepper, record = train(train_u, train_nu, Config(**config), SEED, device)
        runs.append(record)
        value = score(predict(stepper, u[:, 0], nu, LAST)[:, 1:], u[:, 1:])
        print(f"{len(runs)}/{len(configs)} {config} {value:.2e} {record['seconds']:.0f} s", flush=True)
        return value

    search = Search("FNO", evaluate)
    for config in configs:
        search.run(vars(config))
    return {**search.record(), "training": runs}


def tuning():
    before = os.getloadavg()[0]
    result = tune(*load_split("train"), *load_split("validation"), configurations())
    # Training times depend on what else the machine was doing.
    return {"fno": result, "load_average": {"before": before, "after": os.getloadavg()[0]}}
