"""Search for a better FNO, by the rules in docs/improved_fno.md."""

from dataclasses import asdict, replace
from itertools import combinations

import numpy as np

from rom_benchmark.benchmark import SEED
from rom_benchmark.datasets import DATA, load_split
from rom_benchmark.evaluation import LAST
from rom_benchmark.fno_evaluation import load_stepper, train_seeds
from rom_benchmark.metrics import energy_error
from rom_benchmark.results import provenance, read_results, write_results
from rom_benchmark.training import Config, predict
from rom_benchmark.tuning import BUDGET, score

FOLDER = DATA / "fno_search"
# Seeds change the score of one configuration by up to 16 percent. Smaller
# differences than this one therefore count as ties.
TIE = 1.2
# The check at low viscosity fits above this value and scores below it.
SPLIT_NU = 0.04
FINALISTS = 5

# Every configuration of the first round conserves the mean.
CHANGES = {
    "saves_per_call": (2, 4, 8),
    "energy_weight": (1.0, 10.0),
    "calls_per_example": (2, 4),
}


def first_round(published):
    """Conserving the mean alone, then together with one other change."""
    base = replace(published, conserve_mean=True)
    return [base] + [
        replace(base, **{name: value}) for name, values in CHANGES.items() for value in values
    ]


def second_round(first):
    """Combinations of the best value of each change. first holds pairs (config, score).

    A change that is clearly worse than conserving the mean alone is left out.
    """
    base, limit = first[0][0], TIE * first[0][1]
    kept = {}
    for name in CHANGES:
        tried = [pair for pair in first if getattr(pair[0], name) != getattr(base, name)]
        config, value = min(tried, key=lambda pair: pair[1])
        if value <= limit and np.isfinite(value):
            kept[name] = getattr(config, name)
    return [
        replace(base, **{name: kept[name] for name in names})
        for size in range(2, len(kept) + 1)
        for names in combinations(kept, size)
    ]


def third_round(published, scored):
    """The published configuration and the best ones that tie with the lowest score.

    scored holds pairs (config, score) and includes the published configuration.
    """
    limit = TIE * min(value for _, value in scored)
    ties = sorted((pair for pair in scored if pair[1] <= limit), key=lambda pair: pair[1])
    others = [config for config, _ in ties if config != published]
    return [published, *others[:FINALISTS]]


def choose(scored, low):
    """Lowest score at low viscosity among the configurations that tie on all viscosities."""
    values = dict(scored)
    limit = TIE * min(values.values())
    allowed = [pair for pair in low if values[pair[0]] <= limit]
    # If the scores at low viscosity are equal, the other score decides.
    return min(allowed, key=lambda pair: (pair[1], values[pair[0]]))[0]


def measure(stepper, u, nu):
    """The tuning score, and the same average for the size of the energy error."""
    prediction = predict(stepper, u[:, 0], nu, LAST)[:, 1:]
    energy = np.mean(np.abs(energy_error(prediction, u[:, 1:])), axis=1)
    values = score(prediction, u[:, 1:]), float(np.quantile(energy, 0.5, method="higher"))
    # JSON has no infinity. None marks a failed configuration.
    return {k: v if np.isfinite(v) else None for k, v in zip(("score", "energy"), values)}


def load_data():
    """Runs to fit and to score, for all viscosities and for the check at low viscosity."""
    (u, nu), (v, mu) = (load_split(name) for name in ("train", "validation"))
    # Cut before anything else, so that no later time can leak in.
    u, v = (np.array(fields[:, : LAST + 1]) for fields in (u, v))
    high, low = nu >= SPLIT_NU, mu < SPLIT_NU
    # Training runs that this check does not fit may be scored as well.
    unseen = np.concatenate([v[low], u[~high]]), np.concatenate([mu[low], nu[~high]])
    return {"all": ((u, nu), (v, mu)), "low": ((u[high], nu[high]), unseen)}


class Trials:
    """Trains and scores configurations within the budget and keeps every one of them.

    Finished trials are read from their files, so a stopped search can go on.
    """

    def __init__(self, data, folder=FOLDER, device=None):
        self.data, self.folder, self.device = data, folder, device
        self.records = []

    def run(self, config, data="all"):
        if len(self.records) >= BUDGET:
            raise RuntimeError(f"the budget of {BUDGET} configurations is used up")
        if any(r["data"] == data and r["config"] == asdict(config) for r in self.records):
            raise ValueError(f"already tried {config}")
        folder = self.folder / f"trial_{len(self.records) + 1:02}"
        path = folder / "trial.json"
        if path.exists():
            record = read_results(path)["data"]
            if record["data"] != data or record["config"] != asdict(config):
                raise ValueError(f"{path} belongs to another trial")
        else:
            fitted, scored = self.data[data]
            training = train_seeds(config, *fitted, [SEED], folder, self.device)[0]
            result = measure(load_stepper(training, folder, self.device), *scored)
            record = {
                "config": asdict(config), "data": data, **result, "training": training,
                "runs_fitted": len(fitted[1]), "runs_scored": len(scored[1]),
                # The trials may be spread over several starts of the search.
                "git": provenance(SEED)["git"],
            }  # fmt: skip
            write_results(path, record, seed=SEED)
        self.records.append(record)
        print(f"{len(self.records)}: {data} {config} {record['score']}", flush=True)
        return np.inf if record["score"] is None else record["score"]


def search(published, published_score, trials, rounds=3):
    """Run the first rounds of the search. The choice needs all three."""

    def run(configs, data="all"):
        return [(config, trials.run(config, data)) for config in configs]

    result = {"published": asdict(published), "chosen": None}
    scored = run(first_round(published))
    if rounds >= 2:
        scored += run(second_round(scored))
    if rounds >= 3:
        # The published configuration was scored with this seed in the first tuning.
        scored.append((published, published_score))
        low = run(third_round(published, scored), "low")
        result["chosen"] = asdict(choose(scored, low))
    return {**result, "rounds": rounds, "budget": BUDGET, "trials": trials.records}


def reference(runs, data, device=None):
    """Both errors of the published networks, whose spread shows the effect of the seed."""
    return [{"seed": r["seed"], **measure(load_stepper(r, device=device), *data)} for r in runs]
