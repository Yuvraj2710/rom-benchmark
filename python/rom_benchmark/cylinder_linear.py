"""Tuning and test of POD-Galerkin and DMD on the cylinder flow. docs/cylinder_linear.md."""

import time

import numpy as np

from rom_benchmark.cylinder_data import SAVE_EVERY, SAVES, load_split
from rom_benchmark.cylinder_dmd import forecast
from rom_benchmark.cylinder_evaluation import FLOW, LAST, TEST_SPLITS, evaluate, score, score_forecast
from rom_benchmark.cylinder_fields import to_modes
from rom_benchmark.cylinder_galerkin import assemble, energy_coordinates, pod, project, solve_reduced
from rom_benchmark.tuning import Search

POD_RANKS = (20, 40, 60, 80, 120)
POD_DAMPING = (0.0, 0.01, 0.03, 0.1)
STEPS_PER_SAVE = 4
DMD_RANKS = (5, 9, 13, 17, 21)
# Part of the known run that is left out at its start, where the flow still adapts.
DMD_STARTS = (0.0, 0.2, 0.4, 0.6)


class TrainingRuns:
    """Modes of every training run on [0, T], computed when asked for. All at once fill the memory."""

    def __init__(self):
        self.vorticity, self.reynolds = load_split("train")

    def __iter__(self):
        return (to_modes(run[: LAST + 1]) for run in self.vorticity)


class PodGalerkin:
    def __init__(self, runs=None):
        begin = time.perf_counter()
        self.basis = pod(FLOW, TrainingRuns() if runs is None else runs, max(POD_RANKS))
        self.seconds = {"basis": time.perf_counter() - begin, "assembly": {}}
        self._models = {}

    def model(self, rank):
        if rank not in self._models:
            begin = time.perf_counter()
            basis = self.basis.cut(rank)
            self._models[rank] = basis, assemble(FLOW, basis)
            self.seconds["assembly"][rank] = time.perf_counter() - begin
        return self._models[rank]

    def predictor(self, config, saves=SAVES, steps=STEPS_PER_SAVE):
        return galerkin_predictor(*self.model(config["rank"]), config["damping"], saves, steps)


def galerkin_predictor(basis, model, damping, saves, steps):
    """Modes at all saved times from a start field and a Reynolds number."""
    axes = energy_coordinates(FLOW, basis.modes).T  # part of the model, so computed once

    def predict(field, reynolds):
        start = energy_coordinates(FLOW, to_modes(field) - basis.mean) @ axes
        return basis.expand(solve_reduced(model, start, reynolds, damping, SAVE_EVERY / steps, steps, saves))

    return predict


def dmd_predictor(config, end):
    """Continues the fields seen[time, ring, angle] up to an index of the saved times."""

    def predict(seen, _):
        modes = to_modes(seen)
        start = round(config["start"] * (len(seen) - 1))
        later = forecast(FLOW, modes, config["rank"], start, np.arange(len(seen), end + 1))
        return np.concatenate([modes, later])

    return predict


def held(seen, _):
    """The last known field, held fixed: what a forecast must beat."""
    modes = to_modes(seen)
    return np.concatenate([modes, np.repeat(modes[-1:], SAVES + 1 - len(modes), axis=0)])


def _infinite(value):
    """The search marks a failure with infinity, the score with None."""
    return np.inf if value is None else value


def tuning():
    method = PodGalerkin()
    galerkin = Search("POD-Galerkin", lambda c: _infinite(score(method.predictor(c, LAST))))
    for rank in POD_RANKS:
        for damping in POD_DAMPING:
            galerkin.run({"rank": rank, "damping": damping})
    dmd = Search("DMD", lambda c: _infinite(score_forecast(dmd_predictor(c, LAST))))
    for rank in DMD_RANKS:
        for start in DMD_STARTS:
            dmd.run({"rank": rank, "start": start})
    values = method.basis.values
    return {
        "pod_galerkin": galerkin.record(), "dmd": dmd.record(), "seconds": method.seconds,
        "singular_values": (values[: max(POD_RANKS)] / values[0]).tolist(),
        "missing_energy": {r: float(np.sum(values[r:] ** 2) / np.sum(values**2)) for r in POD_RANKS},
    }  # fmt: skip


def final_test(chosen, names=TEST_SPLITS):
    method = PodGalerkin()
    config = chosen["pod_galerkin"]
    basis = method.basis.cut(config["rank"])
    methods = {
        "pod_galerkin": (method.predictor(config), 0),
        "projection": (lambda run, _: basis.expand(project(FLOW, basis, to_modes(run))), SAVES),
        "dmd": (dmd_predictor(chosen["dmd"], SAVES), LAST),
        "held": (held, LAST),
    }
    return {
        "chosen": chosen,
        "splits": {
            name: {m: evaluate(name, predict, seen) for m, (predict, seen) in methods.items()}
            for name in names
        },
    }  # fmt: skip
