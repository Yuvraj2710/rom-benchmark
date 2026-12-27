"""The full solver on coarser grids and with larger steps, as a baseline.

A surrogate is only worth its cost if it beats a full solver that is allowed
to be as inaccurate as the surrogate. docs/coarse_solver.md explains the rules.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from rom_benchmark.benchmark import SAVE_EVERY, STORED_POINTS
from rom_benchmark.burgers import solve
from rom_benchmark.datasets import SAVES, load_split
from rom_benchmark.evaluation import LAST, TEST_SPLITS, measure
from rom_benchmark.tuning import score

GRIDS = [64, 96, 128, 192, 256, 384, 512, 768, 1024]
STEPS_PER_SAVE = [1, 2, 4, 10]
# Saved times at the middle and the end of [0, T] and of (T, 2T].
GROWTH_TIMES = [LAST // 2, LAST, 3 * LAST // 2, 2 * LAST]


def configurations():
    return [{"points": n, "steps_per_save": s} for n in GRIDS for s in STEPS_PER_SAVE]


def work(config):
    """Operations of the transforms, up to a constant. Ranks solvers without a clock."""
    return config["steps_per_save"] * config["points"] * np.log2(config["points"])


def resample(u, points):
    """The same trigonometric polynomial on another grid.

    Only for fields whose modes both grids resolve, such as the initial fields.
    """
    modes = np.fft.rfft(u, norm="forward")
    kept = np.zeros((*u.shape[:-1], points // 2 + 1), dtype=complex)
    count = min(kept.shape[-1], modes.shape[-1])
    kept[..., :count] = modes[..., :count]
    return np.fft.irfft(kept, n=points, norm="forward")


def predict_coarse(initial, nu, config, saves=SAVES):
    """Fields u[run, time, x] on the grid of the initial fields."""
    points = initial.shape[-1]
    dt = SAVE_EVERY / config["steps_per_save"]

    def run(field, viscosity):
        try:
            return solve(field, viscosity, dt, config["steps_per_save"], saves, points)
        except RuntimeError as error:
            if "not finite" not in str(error):
                raise
            return np.full((saves + 1, points), np.nan)

    # Each solve is its own process, so threads are enough to run them at once.
    with ThreadPoolExecutor(4) as pool:
        return np.array(list(pool.map(run, resample(initial, config["points"]), nu)))


def cheapest(entries, target):
    """The entry with the least work whose validation score meets the target."""
    good = [e for e in entries if e["score"] is not None and e["score"] <= target]
    return min(good, key=lambda e: work(e["config"]), default=None)


def coarse_study():
    """Validation score and test errors of every configuration."""
    u, nu = load_split("validation")
    validation = np.array(u[:, : LAST + 1])
    tests = {name: load_split(name) for name in TEST_SPLITS}
    entries = []
    for config in configurations():
        predicted = predict_coarse(validation[:, 0], nu, config, LAST)
        value = score(predicted[:, 1:], validation[:, 1:])
        measured = {
            name: measure(predict_coarse(np.array(t[:, 0]), test_nu, config), np.asarray(t))
            for name, (t, test_nu) in tests.items()
        }
        entries.append({
            "config": config,
            "score": value if np.isfinite(value) else None,
            "splits": {name: m["windows"] for name, m in measured.items()},
            # The whole curves of all configurations would make a large file.
            "median_error_at": {
                name: [m["relative_l2_over_time"]["median"][i] for i in GROWTH_TIMES]
                for name, m in measured.items()
            },
        })  # fmt: skip
        print(config, f"{value:.2e}", flush=True)
    return {"output_points": STORED_POINTS, "entries": entries}
