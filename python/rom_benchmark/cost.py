"""Offline cost, online cost and memory of the full solver and the surrogates.

Everything runs on one thread. docs/cost.md says what is counted.
"""

import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from rom_benchmark.benchmark import DT, POINTS, SAVE_EVERY, SEED, SPLITS, T
from rom_benchmark.burgers import random_fields, run_program
from rom_benchmark.coarse import configurations, resample
from rom_benchmark.datasets import SAVES, STORED_POINTS, load_split
from rom_benchmark.design import DESIGN_SPLIT
from rom_benchmark.dmd import fit
from rom_benchmark.evaluation import LAST
from rom_benchmark.galerkin import assemble
from rom_benchmark.learned_correction import PLAIN, formula_rows
from rom_benchmark.learned_correction import POINTS as CORRECTED_POINTS
from rom_benchmark.local_bases import PUBLISHED, time_run
from rom_benchmark.local_bases import build as build_local
from rom_benchmark.local_bases import predict as predict_local
from rom_benchmark.pod import pod, training_snapshots
from rom_benchmark.stability import ROM_DT
from rom_benchmark.training import Config, build, predict

# Past the tuned rank, to see where the reduced model stops being faster.
RANKS = [11, 21, 41, 61, 81, 101, 121, 141]
NU = 0.05  # the work per run does not depend on it
REPEATS = 15
OFFLINE_REPEATS = 3
ROUNDS = 20  # in which the corrected and the plain solvers take turns
MAX_LOAD = 2.0  # the timings use one core, so the rest must be close to idle


def require_quiet_machine():
    """Timings taken next to other busy programs would be wrong."""
    load = os.getloadavg()[0]
    if load > MAX_LOAD:
        raise RuntimeError(f"load average is {load:.1f}, above {MAX_LOAD}; close other programs")
    return load


def spread(seconds):
    return {
        "median": float(np.median(seconds)),
        "min": float(np.min(seconds)),
        "max": float(np.max(seconds)),
        "repeats": len(seconds),
    }


def _clock(function, repeats):
    """The last result, and the seconds of every repetition."""
    seconds = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = function()
        seconds.append(time.perf_counter() - start)
    return result, spread(seconds)


def _cpp_seconds(initial, nu, dt, repeats, model=None, saves=SAVES, output_points=None):
    """Seconds of every repetition of one run over all saved times, in the C++ library.

    A model selects the reduced solver. Output points apply to the full one.
    """
    with tempfile.TemporaryDirectory() as folder:
        def store(name, array):
            path = Path(folder, f"{name}.npy")
            np.save(path, np.ascontiguousarray(np.atleast_2d(array)))
            return path

        extra = [] if output_points is None else [output_points]
        files = extra if model is None else [
            store("basis", model.basis), store("rates", model.rates),
            store("quadratic", model.quadratic),
        ]  # fmt: skip
        output = run_program(
            "time_solvers", store("initial", initial), nu, dt, round(SAVE_EVERY / dt), saves,
            repeats, *files,
        )  # fmt: skip
    return json.loads(output)["seconds"]


def time_cpp(*arguments, **options):
    """The spread of the seconds of _cpp_seconds, which takes the same arguments."""
    return spread(_cpp_seconds(*arguments, **options))


def _corrected_seconds(initial, nu, filters, repeats, saves=SAVES, output_points=STORED_POINTS):
    """The same for the corrected solver, with one row of filters."""
    with tempfile.TemporaryDirectory() as folder:
        paths = [Path(folder, f"{name}.npy") for name in ("initial", "filters")]
        for path, array in zip(paths, (initial, filters)):
            np.save(path, np.atleast_2d(np.asarray(array, dtype="<f8")))
        output = run_program("time_corrected", paths[0], nu, paths[1], SAVE_EVERY, saves, repeats,
                             output_points)  # fmt: skip
    return json.loads(output)["seconds"]


def galerkin_bytes(model):
    return model.basis.nbytes + model.rates.nbytes + model.quadratic.nbytes


def dmd_bytes(model):
    return model.modes.nbytes + model.eigenvalues.nbytes + model.amplitudes.nbytes


def time_fno(initial, nu, config, repeats, saves=SAVES):
    """One run of a network of this size on the CPU, from field to saved fields.

    The weights are random, because the work does not depend on them. The scale
    of zero keeps the field bounded.
    """
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        stepper = build(config, np.zeros(config.saves_per_call))

        def run():
            return predict(stepper, initial[np.newaxis], np.array([nu]), saves)

        run()  # not timed: sets up transform plans
        return _clock(run, repeats)[1]
    finally:
        torch.set_num_threads(threads)


def cost_study(chosen, repeats=REPEATS):
    load_before = require_quiet_machine()
    field = random_fields(SEED, DESIGN_SPLIT, 1, POINTS)[0]
    stored = field[:: POINTS // STORED_POINTS]

    train = load_split("train")[0]
    snapshots = training_snapshots(train)
    (modes, _), svd = _clock(lambda: pod(snapshots), OFFLINE_REPEATS)
    by_rank = []
    for rank in RANKS:
        model, assembly = _clock(lambda: assemble(modes[:, :rank]), OFFLINE_REPEATS)
        by_rank.append({
            "rank": rank, "assembly": assembly, "bytes": galerkin_bytes(model),
            "online": time_cpp(stored, NU, ROM_DT, repeats, model),
        })  # fmt: skip

    seen = np.array(train[0, : LAST + 1])
    dmd, dmd_fit = _clock(lambda: fit(seen, chosen["dmd"]["rank"]), repeats)
    late = np.arange(LAST + 1, SAVES + 1)
    _, dmd_online = _clock(lambda: dmd.predict(late), repeats)

    return {
        "load_average": {"before": load_before, "after": os.getloadavg()[0]},
        "chosen": chosen,
        "full": {"online": time_cpp(field, NU, DT, repeats), "points": POINTS, "dt": DT},
        "coarse": [
            {**config, "online": time_cpp(
                resample(field, config["points"]), NU, SAVE_EVERY / config["steps_per_save"],
                repeats, output_points=STORED_POINTS,
            )}
            for config in configurations()
        ],
        "pod_galerkin": {"svd": svd, "dt": ROM_DT, "by_rank": by_rank},
        "fno": {"online": time_fno(stored, NU, Config(**chosen["fno"]), repeats)},
        "dmd": {"fit": dmd_fit, "online": dmd_online, "bytes": dmd_bytes(dmd)},
        # Training runs end at T, half of a full run.
        "training_runs": {"count": SPLITS["train"]["count"], "end_time": T},
    }


def local_cost_study(chosen, repeats=REPEATS):
    """The chosen separate bases, one basis, and the two coarse solvers of the comparison."""
    load_before = require_quiet_machine()
    field = random_fields(SEED, DESIGN_SPLIT, 1, POINTS)[0]
    stored = field[:: POINTS // STORED_POINTS]
    snapshots = training_snapshots(load_split("train")[0])
    models = {}
    for name, config in (("published", PUBLISHED), ("chosen", chosen)):
        local, offline = _clock(lambda: build_local(snapshots, config), OFFLINE_REPEATS)
        groups = predict_local(local, stored[np.newaxis], np.array([NU]))[1][0]
        models[name] = {
            "config": config, "offline": offline,
            "online": spread(time_run(local, stored, NU, repeats)),
            "switches": int(np.sum(np.diff(groups) != 0)),
            "bytes": sum(galerkin_bytes(m) for m in local.models),
        }  # fmt: skip
    # The program that timed version 1.0.0, to show that both programs agree.
    plain = time_cpp(stored, NU, ROM_DT, repeats, build_local(snapshots, PUBLISHED).models[0])
    return {
        "load_average": {"before": load_before, "after": os.getloadavg()[0]},
        "models": models, "plain": plain,
        "coarse": {
            str(points): time_cpp(resample(field, points), NU, SAVE_EVERY, repeats,
                                  output_points=STORED_POINTS)
            for points in (96, 192)
        },
    }  # fmt: skip


def in_turn(methods, rounds):
    """The spread of every method over all rounds. A method gives a list of seconds.

    The machine can become slower or faster during the measurement. Each round
    starts with another method, so that this affects all of them alike.
    """
    seconds = {name: [] for name in methods}
    names = list(methods)
    for i in range(rounds):
        first = i % len(names)
        for name in names[first:] + names[:first]:
            seconds[name] += methods[name]()
    return {name: spread(values) for name, values in seconds.items()}


def correction_cost_study(filters, rounds=ROUNDS, repeats=REPEATS):
    """The learned correction, the formula and the plain solvers of the comparison."""
    load_before = require_quiet_machine()
    field = random_fields(SEED, DESIGN_SPLIT, 1, POINTS)[0]
    coarse = resample(field, CORRECTED_POINTS)

    def plain(points):
        initial = resample(field, points)
        return lambda: _cpp_seconds(initial, NU, SAVE_EVERY, repeats, output_points=STORED_POINTS)

    methods = {str(points): plain(points) for points in PLAIN}
    methods["formula"] = lambda: _corrected_seconds(coarse, NU, formula_rows(NU), repeats)
    methods["learned"] = lambda: _corrected_seconds(coarse, NU, filters, repeats)
    online = in_turn(methods, rounds)
    return {
        "load_average": {"before": load_before, "after": os.getloadavg()[0]},
        "rounds": rounds, "online": online,
    }  # fmt: skip
