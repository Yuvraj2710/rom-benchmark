"""Tuning and test evaluation of POD-Galerkin and DMD (docs/tuning.md)."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from rom_benchmark.benchmark import SAVE_EVERY, T
from rom_benchmark.datasets import SAVES, load_split, times
from rom_benchmark.dmd import fit
from rom_benchmark.galerkin import assemble, eddy_damping, solve_reduced
from rom_benchmark.metrics import energy_error, front_position_error, gradient_error, relative_l2
from rom_benchmark.pod import pod, project, training_snapshots
from rom_benchmark.projection import by_window
from rom_benchmark.stability import ROM_DT
from rom_benchmark.tuning import Search, score

LAST = round(T / SAVE_EVERY)  # index of the snapshot at time T
TEST_SPLITS = ("test_interpolation", "test_extrapolation")

# The error falls with rank, so tuning needs an upper limit. The cost of an
# online step grows with the cube of the rank, and early timings put the full
# solver ahead soon after this rank.
POD_RANKS = [11, 21, 41, 61, 81]
POD_STRENGTHS = [0.0, 0.003, 0.01, 0.03]
DMD_RANKS = [1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 35, 40, 50]

METRICS = {
    "relative_l2": relative_l2,
    "energy": energy_error,
    "slope": gradient_error,
    "front": front_position_error,
}


class PodGalerkin:
    """Keeps the training basis, so that every rank uses the same SVD."""

    def __init__(self, u=None):
        """u[run, time, x] is the training data, by default the whole train split."""
        self.modes, _ = pod(training_snapshots(load_split("train")[0] if u is None else u))
        self._models = {}

    def model(self, rank):
        if rank not in self._models:
            self._models[rank] = assemble(self.modes[:, :rank])
        return self._models[rank]

    def predict(self, initial, nu, config, saves=SAVES):
        """Fields u[run, time, x] from the initial fields alone."""
        model = self.model(config["rank"])
        damping = eddy_damping(model, config["damping"])
        steps = round(SAVE_EVERY / ROM_DT)

        def part(runs):
            return solve_reduced(model, initial[runs], nu[runs], ROM_DT, steps, saves, damping)

        # Each part is its own process. The runs are independent.
        with ThreadPoolExecutor(3) as pool:
            states = np.concatenate(list(pool.map(part, np.array_split(np.arange(len(nu)), 3))))
        return states @ model.basis.T


def predict_dmd(seen, rank, saves=SAVES):
    """One model per run, fitted to seen[run, time, x] and continued in time."""
    return np.array([fit(run, rank).predict(np.arange(saves + 1)) for run in seen])


def tune_pod_galerkin(method, u, nu):
    window = u[:, : LAST + 1]

    def evaluate(config):
        return score(method.predict(u[:, 0], nu, config, LAST)[:, 1:], window[:, 1:])

    search = Search("POD-Galerkin", evaluate)
    for rank in POD_RANKS:
        for strength in POD_STRENGTHS:
            search.run({"rank": rank, "damping": strength})
    return search.record()


def tune_dmd(u):
    half = LAST // 2

    def evaluate(config):
        prediction = predict_dmd(u[:, : half + 1], config["rank"], LAST)
        return score(prediction[:, half + 1 :], u[:, half + 1 : LAST + 1])

    search = Search("DMD", evaluate)
    for rank in DMD_RANKS:
        search.run({"rank": rank})
    return search.record()


def tuning():
    u, nu = load_split("validation")
    # Cut before anything else, so that no later time can leak into tuning.
    u = np.array(u[:, : LAST + 1])
    return {"pod_galerkin": tune_pod_galerkin(PodGalerkin(), u, nu), "dmd": tune_dmd(u)}


def _curve(errors):
    """Median and 90th percentile over runs at every saved time."""
    values = np.quantile(errors, [0.5, 0.9], axis=0, method="higher")
    return {
        name: [float(x) if np.isfinite(x) else None for x in row]
        for name, row in zip(("median", "p90"), values)
    }


def measure(prediction, u):
    errors = {name: np.abs(metric(prediction, u)) for name, metric in METRICS.items()}
    return {
        "windows": {name: by_window(e) for name, e in errors.items()},
        "relative_l2_over_time": _curve(errors["relative_l2"]),
    }


def _persistence(u):
    """The field at time T, held fixed: what a forecast must beat."""
    prediction = np.array(u)
    prediction[:, LAST + 1 :] = u[:, LAST : LAST + 1]
    return prediction


def evaluate(chosen):
    """Test errors of the chosen configurations, and errors against rank."""
    method = PodGalerkin()
    splits = {}
    for name in TEST_SPLITS:
        u, nu = load_split(name)
        u = np.asarray(u)
        seen = u[:, : LAST + 1]
        config = chosen["pod_galerkin"]
        basis = method.model(config["rank"]).basis
        ranked = {}
        for rank in POD_RANKS:
            v = method.predict(u[:, 0], nu, {"rank": rank, "damping": config["damping"]})
            ranked[rank] = v
        splits[name] = {
            "pod_galerkin": measure(ranked[config["rank"]], u),
            "projection": measure(project(u, basis), u),
            "dmd": measure(predict_dmd(seen, chosen["dmd"]["rank"]), u),
            "persistence": measure(_persistence(u), u),
            "against_rank": {
                "pod_galerkin": [by_window(relative_l2(ranked[r], u)) for r in POD_RANKS],
                "projection": [
                    by_window(relative_l2(project(u, method.model(r).basis), u)) for r in POD_RANKS
                ],
                "dmd": [by_window(relative_l2(predict_dmd(seen, r), u)) for r in DMD_RANKS],
            },
        }
    return {
        "chosen": chosen,
        "ranks": {"pod_galerkin": POD_RANKS, "projection": POD_RANKS, "dmd": DMD_RANKS},
        "times": times().tolist(),
        "splits": splits,
    }
