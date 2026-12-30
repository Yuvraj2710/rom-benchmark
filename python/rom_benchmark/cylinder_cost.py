"""Time of one run of every method on the cylinder flow, on one thread.

Everything is timed through the functions that the tests use, from the start
field to the modes of the vorticity at all saved times on the stored grid.
"""

import os
from dataclasses import replace

import numpy as np
import torch

from rom_benchmark.cost import _clock, require_quiet_machine
from rom_benchmark.cylinder import Grid, disturbance, solve
from rom_benchmark.cylinder_coarse import predictor as solver
from rom_benchmark.cylinder_data import DT, GRID, SAVE_EVERY, SAVES, SPLITS, STORED, T
from rom_benchmark.cylinder_design import WAIT
from rom_benchmark.cylinder_evaluation import FLOW, LAST
from rom_benchmark.cylinder_fields import apply, move, to_modes
from rom_benchmark.cylinder_fno import GRID as NETWORK_GRID
from rom_benchmark.cylinder_fno import Config, Stepper
from rom_benchmark.cylinder_fno_search import predictor as network
from rom_benchmark.cylinder_galerkin import Basis, ReducedModel, assemble
from rom_benchmark.cylinder_linear import POD_RANKS, STEPS_PER_SAVE, dmd_predictor, galerkin_predictor

REPEATS, SLOW_REPEATS = 7, 3
REYNOLDS = 100.0
REFERENCE = {"rings": GRID.rings, "angles": GRID.angles, "steps_per_save": round(SAVE_EVERY / DT)}


def example_run():
    """Shedding from a coarse solver. Only its size matters for the times."""
    grid = Grid(96, 80)
    start = solve(grid, REYNOLDS, 0.01, 100, 100, disturbance(grid)).last
    run = solve(grid, REYNOLDS, 0.01, SAVES * SAVE_EVERY, SAVE_EVERY, start, 1)
    return move(run.fields, grid, STORED)


def resting_model(rank, seed=0):
    """A reduced model of full size whose state does not change.

    The work does not depend on the numbers, as long as the state stays finite.
    """
    rng = np.random.default_rng(seed)
    shape = (rank, STORED.rings, STORED.angles // 2 + 1)
    modes = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) * 1e-3
    basis = Basis(np.zeros(shape[1:], complex), modes, np.ones(rank))
    model = ReducedModel(np.zeros((2, rank)), np.zeros((2, rank, rank)), np.zeros((rank,) * 3))
    return basis, model


def resting_network(config):
    empty = np.zeros((NETWORK_GRID.rings, NETWORK_GRID.angles)), np.ones(NETWORK_GRID.rings)
    return Stepper(config, *empty, np.zeros((config.saves_per_call, NETWORK_GRID.rings)))


def galerkin_bytes(rank):
    """Mean, modes, the axes that give the state of a field, and the matrices."""
    field = 16 * STORED.rings * (STORED.angles // 2 + 1)
    return (1 + 2 * rank) * field + 8 * (2 * rank + 2 * rank**2 + rank**3)


def cost_study(solvers, fno, dmd):
    """solvers are configurations of the coarse solver, fno and dmd the chosen settings."""
    load = require_quiet_machine()
    torch.set_num_threads(1)
    run = example_run()
    start = run[0]
    apply(FLOW.streamfunctions, to_modes(run[:1]))  # not timed: sets up matrices
    FLOW.energy_factors

    def timed(predict, given, repeats):
        result, seconds = _clock(lambda: predict(given, REYNOLDS), repeats)
        if not np.all(np.isfinite(result[-1])):
            raise RuntimeError("a run that blows up ends early, so its time means nothing")
        return seconds

    ranks = []
    for rank in POD_RANKS:
        basis, model = resting_model(rank)
        ranks.append({
            "rank": rank, "bytes": galerkin_bytes(rank),
            "online": timed(galerkin_predictor(basis, model, 0.0, SAVES, STEPS_PER_SAVE), start, REPEATS),
            "assembly": _clock(lambda: assemble(FLOW, replace(basis)), 1)[1],
        })  # fmt: skip
    predict = network(resting_network(Config(**fno)).to("cpu"))
    predict(start, REYNOLDS)  # not timed: sets up transform plans
    return {
        "reference": {**REFERENCE, "online": timed(solver(REFERENCE), start, SLOW_REPEATS)},
        "solvers": [{"config": c, "online": timed(solver(c), start, SLOW_REPEATS)} for c in solvers],
        "pod_galerkin": ranks,
        "fno": {"config": fno, "online": timed(predict, start, SLOW_REPEATS)},
        "dmd": {"config": dmd, "online": timed(dmd_predictor(dmd, SAVES), run[: LAST + 1], REPEATS)},
        # The start of every training run is made at another Reynolds number first.
        "training_runs": {
            "count": SPLITS["train"]["count"], "end_time": T, "before": float(np.mean(WAIT)),
        },
        "load_average": {"before": load, "after": os.getloadavg()[0]},
    }  # fmt: skip
