"""Choice of run length, grid and time step of the cylinder datasets.

The rules were fixed before the study was run. docs/cylinder_datasets.md explains them.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from functools import cache

import numpy as np

from rom_benchmark.benchmark import SEED
from rom_benchmark.cylinder import Grid, cycles, disturbance, solve
from rom_benchmark.cylinder_fields import Flow, move, to_modes

TRAINED = (60.0, 140.0)  # Reynolds numbers of the training range
BELOW_3D = 180.0  # real wakes become three-dimensional at about 190
FIRST = 100.0  # Reynolds number of the shedding that every start is made from
SPIN = 150.0  # time from rest to settled shedding
WAIT = (50.0, 58.0)  # time at the first Reynolds number, over more than one period
# A random stream used for nothing else, so no choice is made on test data.
DESIGN_STREAM = 9

# Rule 1: the smallest multiple of ten after which the lift amplitude of this
# share of the runs stays within this distance of its final value.
SETTLED_SHARE, SETTLED = 0.95, 0.05
HORIZONS = range(10, 100, 10)
SETTLING_RUNS, SETTLING_END = 32, 120.0
SETTLING = (Grid(128, 85), 0.01)

# Rule 2: the coarsest grid and the largest step whose velocity error against the
# finest one stays below this share of the fluctuations, for all runs and times.
TOLERANCE = 0.05
FINEST = (Grid(256, 225), 0.0025)
RINGS, ANGLES, STEPS = (85, 113, 169), (128, 192), (0.01, 0.005)
# No number of rings above met the tolerance, so finer ones were added, with a finer
# reference. It has the angles and the step that the rule chose.
MORE_RINGS, FINER = (169, 225, 281), (Grid(192, 337), 0.005)
RESOLUTION_NUMBERS = (62.0, 100.0, 140.0, 180.0)


def start(stream, index):
    """Reynolds number and duration of the shedding before a run begins."""
    draw = np.random.default_rng([SEED, stream, index]).random(2)
    low, high = TRAINED
    # Rounded, so that the duration is a multiple of every time step.
    return float(low + draw[0] * (high - low)), round(float(WAIT[0] + draw[1] * (WAIT[1] - WAIT[0])), 1)


@cache
def settled_field(grid, dt):
    """Periodic shedding, which every other start is made from."""
    return solve(grid, FIRST, dt, SPIN, SPIN, disturbance(grid)).last


def initial_field(grid, dt, stream, index):
    reynolds, wait = start(stream, index)
    return solve(grid, reynolds, dt, wait, wait, settled_field(grid, dt)).last


def settling_time(time, lift):
    """End of the last period whose lift amplitude is far from the final one."""
    passes = cycles(time, lift)
    amplitude = np.array([np.ptp(lift[(time >= a) & (time < b)]) for a, b in zip(passes, passes[1:])])
    far = np.flatnonzero(np.abs(amplitude / amplitude[-1] - 1) > SETTLED)
    return float(passes[far[-1] + 1]) if len(far) else 0.0


def settling_study(pool):
    grid, dt = SETTLING
    settled_field(grid, dt)
    numbers = TRAINED[0] + (np.arange(SETTLING_RUNS) + 0.5) / SETTLING_RUNS * (TRAINED[1] - TRAINED[0])

    def run(i):
        h = solve(grid, numbers[i], dt, SETTLING_END, 0.1, initial_field(grid, dt, DESIGN_STREAM, i))
        return settling_time(h.time, h.lift)

    times = list(pool.map(run, range(SETTLING_RUNS)))
    late = float(np.quantile(times, SETTLED_SHARE))
    return {
        "reynolds": numbers.tolist(), "before": [start(DESIGN_STREAM, i)[0] for i in range(SETTLING_RUNS)],
        "times": times, "quantile": late, "T": next(t for t in HORIZONS if t >= late),
    }  # fmt: skip


def velocity_error(flow, predicted, reference):
    """Norm of the velocity error at every time over that of the fluctuations.

    The fluctuations are measured in the second half, where the flow is periodic.
    An error of one is that of the mean flow, and an error of about 1.4 that of a
    flow of the right strength whose phase is unrelated.
    """
    late = reference[len(reference) // 2 :]
    size = np.sqrt(np.mean(flow.norm(late - late.mean(axis=0)) ** 2))
    return flow.norm(predicted - reference) / size


def resolution_study(end, pool, finest, names):
    """Largest error of every run, for series that each vary one setting of the finest case."""
    grid, dt = finest
    settled_field(*finest)
    starts = list(pool.map(lambda i: initial_field(*finest, DESIGN_STREAM, i), range(len(RESOLUTION_NUMBERS))))
    flow = Flow(grid)

    def fields(case, i):
        """Modes of a run on the finest grid, with the same start for every case."""
        coarse, step = case
        run = solve(coarse, RESOLUTION_NUMBERS[i], step, end, 2.0, move(starts[i], grid, coarse), 1)
        return to_modes(move(run.fields, coarse, grid))

    numbers = range(len(RESOLUTION_NUMBERS))
    reference = list(pool.map(lambda i: fields(finest, i), numbers))
    flow.energy_factors  # computed once here and not by several threads

    def worst(case, i):
        """None if the solution blows up."""
        try:
            return float(np.max(velocity_error(flow, fields(case, i), reference[i])))
        except RuntimeError as error:
            if "not finite" not in str(error):
                raise
            return None

    def errors(case):
        return list(pool.map(lambda i: worst(case, i), numbers))

    cases = {
        "rings": lambda n: (Grid(grid.angles, n), dt),
        "angles": lambda n: (Grid(n, grid.rings), dt),
        "time step": lambda step: (grid, step),
    }
    result = {"reynolds": list(RESOLUTION_NUMBERS), "finest": {**asdict(grid), "dt": dt}}
    for name, values in names.items():
        key = "dt" if name == "time step" else name
        result[name] = {key: list(values), "errors": [errors(cases[name](v)) for v in values]}
    return result


def coarsest(series, name):
    """None means that no candidate meets the tolerance."""
    for value, errors in zip(series[name], series["errors"]):
        if None not in errors and max(errors) < TOLERANCE:
            return value
    return None


def design_study():
    # Each solve is its own process, so threads are enough to run them at once.
    with ThreadPoolExecutor(4) as pool:
        settling = settling_study(pool)
        resolution = resolution_study(
            2.0 * settling["T"], pool, FINEST, {"rings": RINGS, "angles": ANGLES, "time step": STEPS}
        )
    return {
        "rules": {"share": SETTLED_SHARE, "settled": SETTLED, "tolerance": TOLERANCE},
        "settling": settling, "resolution": resolution,
        "chosen": {
            "T": settling["T"], "rings": coarsest(resolution["rings"], "rings"),
            "angles": coarsest(resolution["angles"], "angles"),
            "dt": coarsest(resolution["time step"], "dt"),
        },
    }  # fmt: skip


def more_rings_study(horizon):
    with ThreadPoolExecutor(4) as pool:
        resolution = resolution_study(2.0 * horizon, pool, FINER, {"rings": MORE_RINGS})
    return {"resolution": resolution, "chosen": coarsest(resolution["rings"], "rings")}
