"""Does the reduced model stay stable at low viscosity, and does damping help?

Uses fields and viscosities of its own, because comparing stabilizations on a
test split would be tuning on test data.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from rom_benchmark.benchmark import DT, POINTS, SAVE_EVERY, STORED_POINTS
from rom_benchmark.burgers import random_fields, solve
from rom_benchmark.datasets import SAVES, load_split
from rom_benchmark.design import DESIGN_SPLIT, SEED
from rom_benchmark.galerkin import assemble, eddy_damping, solve_reduced
from rom_benchmark.metrics import energy_error, gradient_error, relative_l2
from rom_benchmark.pod import pod, project, training_snapshots
from rom_benchmark.projection import by_window

VISCOSITIES = [0.01, 0.05]
RANKS = [11, 21, 41, 61]
STRENGTHS = [0.0, 0.003, 0.01, 0.03, 0.1]
RUNS = 16
# Convection of the reduced modes is slower than that of the full grid, so a
# larger step than that of the full solver is accurate enough.
ROM_DT = 0.01


def reference(nu):
    fields = random_fields(SEED, DESIGN_SPLIT, RUNS, POINTS)
    with ThreadPoolExecutor(3) as pool:
        runs = pool.map(lambda u: solve(u, nu, DT, round(SAVE_EVERY / DT), SAVES), fields)
        return np.array([run[:, :: POINTS // STORED_POINTS] for run in runs])


def _run(model, u, nu, strength, dt=ROM_DT):
    damping = eddy_damping(model, strength)
    steps = round(SAVE_EVERY / dt)
    states = solve_reduced(model, u[:, 0], np.full(len(u), nu), dt, steps, SAVES, damping)
    return states @ model.basis.T


def _energy_growth(v):
    """Largest relative increase of energy between saved times. Not above zero
    for a stable model, since convection conserves energy."""
    energy = np.sum(v**2, axis=2)
    return float(np.max(energy[:, 1:] / energy[:, :-1] - 1))


def _case(model, u, nu):
    trials = []
    for strength in STRENGTHS:
        v = _run(model, u, nu, strength)
        trials.append({
            "strength": strength,
            "relative_l2": by_window(relative_l2(v, u)),
            "energy": by_window(np.abs(energy_error(v, u))),
            "slope": by_window(np.abs(gradient_error(v, u))),
            "largest_energy_growth": _energy_growth(v),
        })  # fmt: skip
    halved = _run(model, u[:4], nu, 0.0, ROM_DT / 2) - _run(model, u[:4], nu, 0.0)
    return {
        "nu": nu,
        "rank": model.rank,
        "projection": by_window(relative_l2(project(u, model.basis), u)),
        "change_when_dt_is_halved": float(np.max(np.abs(halved))),
        "trials": trials,
    }


def stability_study():
    modes, _ = pod(training_snapshots(load_split("train")[0]))
    models = [assemble(modes[:, :rank]) for rank in RANKS]
    cases = []
    for nu in VISCOSITIES:
        u = reference(nu)
        with ThreadPoolExecutor(3) as pool:
            cases += pool.map(lambda model: _case(model, u, nu), models)
    return {"runs": RUNS, "dt": ROM_DT, "cases": cases}
