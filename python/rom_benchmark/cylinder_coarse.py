"""The solver of the cylinder flow on coarser grids and with larger steps, as a baseline."""

import numpy as np

from rom_benchmark.cylinder import Grid, solve
from rom_benchmark.cylinder_data import SAVE_EVERY, SAVES, STORED
from rom_benchmark.cylinder_evaluation import LAST, TEST_SPLITS, evaluate, score
from rom_benchmark.cylinder_fields import move, to_modes

RINGS = (40, 57, 80, 113, 160)
ANGLES = (32, 48, 64, 96, 128)
STEPS_PER_SAVE = (10, 20, 40)


# Added after these, because even the best of them had a score of 0.09.
MORE = {"rings": (113, 160, 225), "angles": (128, 192), "steps": (80,)}


def configurations(rings=RINGS, angles=ANGLES, steps=STEPS_PER_SAVE):
    return [
        {"rings": n, "angles": a, "steps_per_save": s} for n in rings for a in angles for s in steps
    ]


def work(config):
    """Operations of the transforms, up to a constant. Ranks solvers without a clock."""
    angles = config["angles"]
    return config["steps_per_save"] * config["rings"] * angles * np.log2(angles)


def predictor(config, saves=SAVES):
    """Modes on the stored grid at all saved times. NaN if the solution blows up."""
    grid = Grid(config["angles"], config["rings"])

    def predict(field, reynolds):
        start = move(field, STORED, grid)
        dt = SAVE_EVERY / config["steps_per_save"]
        try:
            run = solve(grid, reynolds, dt, saves * SAVE_EVERY, SAVE_EVERY, start, 1)
        except RuntimeError as error:
            if "not finite" not in str(error):
                raise
            return np.full((saves + 1, STORED.rings, STORED.angles // 2 + 1), np.nan + 0j)
        return to_modes(move(run.fields, grid, STORED))

    return predict


def coarse_study(configs):
    """Validation score and test errors of every configuration."""
    entries = []
    for config in configs:
        value = score(predictor(config, LAST))
        # A solver that fails on validation is no baseline, so its tests are not run.
        splits = {} if value is None else {n: evaluate(n, predictor(config))["errors"] for n in TEST_SPLITS}
        entries.append({"config": config, "score": value, "splits": splits})
        print(config, value, flush=True)
    return {"entries": entries}
