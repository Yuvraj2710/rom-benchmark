"""Choice of time horizon, grid and time step, by rules fixed before measuring."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from rom_benchmark.benchmark import SEED
from rom_benchmark.burgers import random_fields, solve

# A random stream used for nothing else, so no choice is made on test data.
DESIGN_SPLIT = 9
LOWEST_NU, HIGHEST_NU = 0.01, 0.10

# Rule 1: T is the smallest power of two for which this share of the fields
# would have formed a shock by T / 2 without viscosity.
SHOCK_SHARE = 0.95
# Rule 2: the coarsest grid and the largest step whose worst maximum-norm error
# over [0, 2T] at the lowest viscosity stays below this.
TOLERANCE = 1e-6

REFERENCE = {"points": 4096, "dt": 2.5e-4}
GRIDS = [512, 1024, 2048]
STEPS = [2e-3, 1e-3, 5e-4]
SAVE_EVERY = 0.1
COMMON_POINTS = 512


def shock_times(fields):
    """Time at which the inviscid solution breaks, 1 / max(-u0')."""
    modes = np.arange(fields.shape[1] // 2 + 1)
    slope = np.fft.irfft(1j * modes * np.fft.rfft(fields), axis=1)
    return 1 / np.max(-slope, axis=1)


def horizon(times):
    late = float(np.quantile(times, SHOCK_SHARE))
    return float(2.0 ** np.ceil(np.log2(2 * late))), late


def _solve_all(points, dt, nu, end_time, count):
    fields = random_fields(SEED, DESIGN_SPLIT, count, points)
    per_save, saves = round(SAVE_EVERY / dt), round(end_time / SAVE_EVERY)
    # Each solve is its own process, so threads are enough to run them at once.
    with ThreadPoolExecutor(4) as pool:
        runs = pool.map(lambda u: solve(u, nu, dt, per_save, saves), fields)
        return np.array(list(runs))


def resolution_study(end_time, count):
    """Worst error over all fields, saved times and common grid points."""

    def sampled(points, dt):
        runs = _solve_all(points, dt, LOWEST_NU, end_time, count)
        return runs[:, :, :: points // COMMON_POINTS]

    reference = sampled(**REFERENCE)

    def worst(points, dt):
        return float(np.max(np.abs(sampled(points, dt) - reference)))

    return {
        "space": {
            "points": GRIDS,
            "dt": REFERENCE["dt"],
            "errors": [worst(n, REFERENCE["dt"]) for n in GRIDS],
        },
        "time": {
            "points": max(GRIDS),
            "dt": STEPS,
            "errors": [worst(max(GRIDS), dt) for dt in STEPS],
        },
        "reference": REFERENCE,
    }


def energy_history(nu, end_time, count):
    """Energy relative to its initial value: median and extremes over fields."""
    runs = _solve_all(1024, 1e-3, nu, end_time, count)
    energy = np.mean(runs**2, axis=2)
    low, middle, high = np.quantile(energy / energy[:, :1], [0, 0.5, 1], axis=0)
    return {"nu": nu, "min": low.tolist(), "median": middle.tolist(), "max": high.tolist()}


def design_study(shock_fields=256, solved_fields=16):
    fields = random_fields(SEED, DESIGN_SPLIT, shock_fields, 1024)
    end, late = horizon(shock_times(fields))
    resolution = resolution_study(2 * end, solved_fields)
    space, time = resolution["space"], resolution["time"]
    return {
        "rules": {"shock_share": SHOCK_SHARE, "tolerance": TOLERANCE},
        "fields": {"shock_times": shock_fields, "solved": solved_fields},
        "horizon": {"shock_time_quantile": late, "T": end},
        "resolution": resolution,
        # None means that no candidate met the tolerance.
        "chosen": {
            "points": next((n for n, e in zip(GRIDS, space["errors"]) if e < TOLERANCE), None),
            "dt": next((d for d, e in zip(STEPS, time["errors"]) if e < TOLERANCE), None),
        },
        "energy": {
            "times": (np.arange(round(2 * end / SAVE_EVERY) + 1) * SAVE_EVERY).tolist(),
            "histories": [energy_history(nu, 2 * end, solved_fields) for nu in (LOWEST_NU, HIGHEST_NU)],
        },
    }
