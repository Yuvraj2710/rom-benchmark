"""Errors of any method on a dataset of the cylinder flow."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from rom_benchmark.cylinder_data import SAVES, STORED, load_split, times
from rom_benchmark.cylinder_fields import Flow, to_modes
from rom_benchmark.cylinder_metrics import run_errors, velocity_error
from rom_benchmark.metrics import summarize

TEST_SPLITS = ("test_interpolation", "test_extrapolation")
FLOW = Flow(STORED)
LAST = SAVES // 2  # index of T


def evaluate(name, predict, threads=4):
    """Errors over the runs of a split.

    predict(field, reynolds) gets the vorticity at the start and gives the modes
    [time, ring, wavenumber] at all saved times, on the stored grid.
    """
    vorticity, reynolds = load_split(name)
    FLOW.energy_factors  # computed once here and not by several threads

    def run(i):
        reference = to_modes(vorticity[i])
        return run_errors(FLOW, times(), predict(vorticity[i, 0], reynolds[i]), reference, reynolds[i])

    with ThreadPoolExecutor(threads) as pool:
        curves, errors = zip(*pool.map(run, range(len(reynolds))))
    curves = np.array(curves)
    return {
        "errors": {key: summarize([e[key] for e in errors]) for key in errors[0]},
        "runs": {key: [_finite(e[key]) for e in errors] for key in errors[0]},
        "over_time": [summarize(curve) for curve in curves.T],
    }


def _finite(value):
    return float(value) if np.isfinite(value) else None


def score(predict, threads=4):
    """Median over the validation runs of the mean velocity error on (0, T].

    Nothing after T is used, not even for the size of the fluctuations. None if
    half of the runs broke. predict gives the modes at the saved times in [0, T].
    """
    vorticity, reynolds = load_split("validation")
    FLOW.energy_factors

    def run(i):
        reference = to_modes(vorticity[i, : LAST + 1])
        predicted = predict(vorticity[i, 0], reynolds[i])
        return np.mean(velocity_error(FLOW, predicted, reference)[1:])

    with ThreadPoolExecutor(threads) as pool:
        return _finite(np.median(list(pool.map(run, range(len(reynolds))))))
