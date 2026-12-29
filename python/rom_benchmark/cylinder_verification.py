"""How grid, time step and domain change the cylinder flow, against published values."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

import numpy as np

from rom_benchmark.cylinder import WALL, Grid, disturbance, shedding, solve
from rom_benchmark.results import REPO, read_results
from rom_benchmark.tables import replace_block

STEADY, PERIODIC = 40, 100  # Reynolds numbers
END = 150.0
SETTLED = 0.7  # part of the run that is left out before anything is measured
# Of log(r), for grids with other outer radii. It keeps all modes that 256 angles allow.
SPACING = np.log(30 / WALL) / 159


def domain(angles, sponge):
    """A grid with this spacing that ends at 1.5 times the start of the damping."""
    outer = 1.5 * sponge
    return Grid(angles, round(np.log(outer / WALL) / SPACING) + 1, outer, sponge)


# Each series varies one thing. The steps are the largest round ones that are stable.
STEADY_SERIES = {
    "rings": [(Grid(192, n), 0.005) for n in (57, 80, 113, 160)],
    "domain": [(domain(256, s), 0.005) for s in (10.0, 20.0, 40.0, 80.0)],
}
PERIODIC_SERIES = {
    "rings": [(Grid(192, n), 0.005) for n in (57, 80, 113, 160, 226)],
    "angles": [(Grid(n, 113), 0.005) for n in (64, 96, 128, 192, 256)],
    "time step": [(Grid(128, 113), dt) for dt in (0.01, 0.005, 0.0025)],
    "domain": [(domain(256, s), 0.005) for s in (10.0, 20.0, 40.0)],
}


def separation(wall):
    """Angle in degrees from the front at which the flow leaves the upper wall.

    The vorticity at the wall changes its sign there.
    """
    fine = 32 * len(wall)
    values = np.fft.irfft(np.fft.rfft(wall, norm="forward"), n=fine, norm="forward")
    angle = 360 * np.arange(fine) / fine
    upper = (angle > 10) & (angle < 120)
    angle, values = angle[upper], values[upper]
    i = np.flatnonzero(np.sign(values[:-1]) != np.sign(values[1:]))
    if len(i) != 1:
        raise ValueError("expected one point of separation")
    a, b = values[i[0]], values[i[0] + 1]
    return float(180 - angle[i[0]] - a / (a - b) * (angle[1] - angle[0]))


def steady_run(case):
    grid, dt = case
    history = solve(grid, STEADY, dt, END, 1.0)
    return {
        "drag": float(history.drag[-1]), "wake": float(history.wake[-1]),
        "separation": separation(history.last[0]),
        # What is left of the start, as the change of the drag over ten time units.
        "drift": float(abs(history.drag[-1] / history.drag[-11] - 1)),
    }  # fmt: skip


def periodic_run(case):
    grid, dt = case
    return shedding(solve(grid, PERIODIC, dt, END, 0.1, disturbance(grid)), SETTLED * END)


def study():
    """Every run of both series. Runs that appear twice are done once."""
    jobs = {
        (run, case): None
        for run, series in ((steady_run, STEADY_SERIES), (periodic_run, PERIODIC_SERIES))
        for cases in series.values() for case in cases
    }  # fmt: skip
    # Each run is its own process, so threads are enough.
    with ThreadPoolExecutor(4) as pool:
        for job, result in zip(jobs, pool.map(lambda job: job[0](job[1]), jobs)):
            jobs[job] = result

    def collect(run, series):
        return {
            name: [{**asdict(grid), "dt": dt, **jobs[run, (grid, dt)]} for grid, dt in cases]
            for name, cases in series.items()
        }

    return {
        "end": END, "steady": collect(steady_run, STEADY_SERIES),
        "periodic": collect(periodic_run, PERIODIC_SERIES),
    }  # fmt: skip


def _table(series, columns):
    lines = [
        "| Varied | Angles | Rings | Damped beyond | Time step | " + " | ".join(columns) + " |",
        "|---" * (5 + len(columns)) + "|",
    ]
    for name, runs in series.items():
        for run in runs:
            grid = f"{run['angles']} | {run['rings']} | {run['sponge']:g} | {run['dt']:g}"
            values = " | ".join(f"{run[key]:{form}}" for key, form in columns.values())
            lines.append(f"| {name.capitalize()} | {grid} | {values} |")
    return "\n".join(lines)


def cylinder_solver_page(text):
    data = read_results(REPO / "results/cylinder_verification.json")["data"]
    steady = {"Drag": ("drag", ".3f"), "Wake length": ("wake", ".3f"),
              "Separation (degrees)": ("separation", ".1f")}  # fmt: skip
    periodic = {"Strouhal number": ("strouhal", ".4f"), "Mean drag": ("drag", ".3f"),
                "Lift amplitude": ("lift", ".3f")}  # fmt: skip
    text = replace_block(text, "steady", _table(data["steady"], steady))
    return replace_block(text, "periodic", _table(data["periodic"], periodic))
