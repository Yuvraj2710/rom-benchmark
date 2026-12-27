"""Which runs each method predicts worst, and measurements that test why.

Everything here is a diagnosis of the models already chosen. Nothing is fitted
or selected with it. docs/failures.md draws the conclusions.
"""

import numpy as np
import torch

from rom_benchmark.coarse import cheapest, predict_coarse
from rom_benchmark.datasets import load_split, times
from rom_benchmark.dmd import fit
from rom_benchmark.evaluation import LAST, TEST_SPLITS, PodGalerkin, predict_dmd
from rom_benchmark.fno_evaluation import WEIGHTS, load_stepper
from rom_benchmark.metrics import derivative, relative_l2
from rom_benchmark.pod import project
from rom_benchmark.results import REPO, read_results
from rom_benchmark.training import _tensor, coarsen, predict

EARLY, LATE = slice(0, LAST + 1), slice(LAST + 1, None)
# Factors on the viscosity for the test whether the FNO solves the equation
# with a wrong viscosity.
FACTORS = [0.8, 0.85, 0.9, 0.95, 0.98, 0.99, 1.0, 1.01, 1.02, 1.05, 1.1, 1.15, 1.2, 1.3, 1.4]
SWAP_TIMES = [30, 60, 100, 150]
ACCURATE = {"points": 1024, "steps_per_save": 4}
PROFILE_STRIDE = 2


def steepest(u):
    """Largest slope of each run over all given times."""
    return np.max(np.abs(derivative(u)), axis=(1, 2))


def beyond(u, cutoff):
    """Relative norm of the modes above a cutoff: what a coarse grid cannot hold."""
    modes = np.fft.rfft(u)
    modes[..., : cutoff + 1] = 0
    tail = np.fft.irfft(modes, n=u.shape[-1])
    return np.linalg.norm(tail, axis=-1) / np.linalg.norm(u, axis=-1)


def seen_subspace_error(u, rank):
    """Error of projecting the later fields onto the leading directions of the seen ones.

    DMD predicts combinations of such directions. Its modes span a slightly
    different space of the same rank, so this is close to a lower bound of its
    error but not exactly one.
    """
    errors = []
    for run in u:
        basis = np.linalg.svd(run[EARLY], full_matrices=False)[2][:rank].T
        errors.append(np.mean(relative_l2(project(run[LATE], basis), run[LATE])))
    return np.array(errors)


def linear_map_error(run, rank):
    """Error of single steps of the DMD map from the true field, on seen and later times.

    Only the part inside the seen span is counted. It is not caused by missing
    modes, so it shows whether the map still describes the dynamics.
    """
    seen = run[EARLY]
    left, values, right = np.linalg.svd(seen[:-1].T, full_matrices=False)
    left = left[:, :rank]
    reduced = left.T @ seen[1:].T @ right[:rank].T / values[:rank]
    states = run @ left
    errors = np.linalg.norm(states[:-1] @ reduced.T - states[1:], axis=1)
    errors /= np.linalg.norm(run[1:], axis=1)
    return float(np.mean(errors[:LAST])), float(np.mean(errors[LAST:]))


def one_step(stepper, fields, nu):
    """Prediction of the next saved time on the grid of the network."""
    device = stepper.scale.device
    with torch.no_grad():
        return stepper(_tensor(coarsen(fields), device), _tensor(nu, device))[:, 0].cpu().numpy()


def one_step_errors(stepper, u, nu):
    """Error of single steps that start from the true field, per run and time."""
    return np.array([
        relative_l2(one_step(stepper, u[:, i], nu), coarsen(u[:, i + 1]))
        for i in range(u.shape[1] - 1)
    ]).T  # fmt: skip


def viscosity_variants(initial, nu):
    """Solutions for the viscosity times each factor."""
    return [predict_coarse(initial, nu * f, {"points": 512, "steps_per_save": 1}) for f in FACTORS]


def wrong_viscosity(prediction, solutions, window):
    """Per run, the share of the error left at the best viscosity factor, and the factor."""
    errors = np.array([
        np.mean(relative_l2(prediction, s)[:, window], axis=1) for s in solutions
    ])  # fmt: skip
    best = np.argmin(errors, axis=0)
    return np.min(errors, axis=0) / errors[FACTORS.index(1.0)], np.array(FACTORS)[best]


def swapped(steppers, splits):
    """One-step errors for every pairing of fields and viscosities of the two splits.

    The runs of both splits share initial fields, so a pair differs only in how
    steep the field has become and in the viscosity of the next step.
    """
    result = {}
    for fields_from in TEST_SPLITS:
        for viscosity_from in TEST_SPLITS:
            errors = []
            for i in SWAP_TIMES:
                fields, nu = np.array(splits[fields_from][0][:, i]), splits[viscosity_from][1]
                true = coarsen(predict_coarse(fields, nu, ACCURATE, 1)[:, 1])
                errors.append([relative_l2(one_step(s, fields, nu), true) for s in steppers])
            result[f"{fields_from} field, {viscosity_from} viscosity"] = float(np.median(errors))
    return result


def profile(u, prediction, errors, window):
    """The worst run of a window at the saved time of its largest error."""
    run = int(np.argmax(np.mean(errors[:, window], axis=1)))
    offset = window.start or 0
    time = offset + int(np.argmax(errors[run, window]))
    return {
        "run": run,
        "time": float(times()[time]),
        "error": float(errors[run, time]),
        "true": u[run, time, ::PROFILE_STRIDE].tolist(),
        "predicted": prediction[run, time, ::PROFILE_STRIDE].tolist(),
    }


def _means(errors):
    return {
        "[0, T]": np.mean(errors[:, EARLY], axis=1).tolist(),
        "(T, 2T]": np.mean(errors[:, LATE], axis=1).tolist(),
    }


def failure_study(folder=WEIGHTS):
    def data(name):
        return read_results(REPO / f"results/{name}.json")["data"]

    chosen = data("evaluation_linear")["chosen"]
    runs = data("training_fno")["runs"]
    tuned = data("tuning_linear")["pod_galerkin"]["trials"]
    target = min(t["score"] for t in tuned if t["score"] is not None)
    config = cheapest(data("coarse_solver")["entries"], target)["config"]
    steppers = [load_stepper(run, folder) for run in runs]
    galerkin = PodGalerkin()
    basis = galerkin.model(chosen["pod_galerkin"]["rank"]).basis
    train = load_split("train")[0]
    loaded = {name: load_split(name) for name in TEST_SPLITS}
    study = {
        "coarse_config": config,
        "training_steepest": float(np.max(steepest(np.array(train[:, EARLY])))),
        "swap": swapped(steppers, loaded),
        "splits": {},
    }
    for name, (u, nu) in loaded.items():
        u = np.array(u)
        networks = [predict(s, u[:, 0], nu) for s in steppers]
        network_errors = np.array([relative_l2(p, u) for p in networks])
        predictions = {
            "pod_galerkin": galerkin.predict(u[:, 0], nu, chosen["pod_galerkin"]),
            "dmd": predict_dmd(u[:, EARLY], chosen["dmd"]["rank"]),
            "coarse": predict_coarse(u[:, 0], nu, config),
        }
        errors = {key: relative_l2(p, u) for key, p in predictions.items()}
        steps = np.array([one_step_errors(s, u, nu) for s in steppers])
        variants = viscosity_variants(u[:, 0], nu)
        refit = [wrong_viscosity(p, variants, EARLY) for p in networks]
        growth = [np.max(np.abs(fit(r, chosen["dmd"]["rank"]).eigenvalues)) for r in u[:, EARLY]]
        study["splits"][name] = {
            "nu": nu.tolist(),
            "steepest": {"[0, T]": steepest(u[:, EARLY]).tolist(), "[0, 2T]": steepest(u).tolist()},
            "errors": {
                **{key: _means(e) for key, e in errors.items()},
                "fno": [_means(e) for e in network_errors],
            },
            "projection": _means(relative_l2(project(u, basis), u)),
            "beyond_coarse_grid": _means(beyond(u, (config["points"] - 1) // 3)),
            "dmd_subspace": seen_subspace_error(u, chosen["dmd"]["rank"]).tolist(),
            "dmd_map_error": [linear_map_error(r, chosen["dmd"]["rank"]) for r in u],
            "dmd_largest_eigenvalue": [float(g) for g in growth],
            "fno_one_step": np.mean(steps[:, :, :LAST], axis=2).tolist(),
            # Above one, the rollout amplifies the errors of its steps.
            "fno_error_over_sum_of_steps": (
                network_errors[:, :, LAST] / np.sum(steps[:, :, :LAST], axis=2)
            ).tolist(),
            "fno_refit": {
                "error_left": [left.tolist() for left, _ in refit],
                "factor": [factor.tolist() for _, factor in refit],
            },
            "worst": {
                **{key: profile(u, p, errors[key], LATE) for key, p in predictions.items()},
                "fno": profile(u, networks[0], network_errors[0], LATE),
            },
        }
    return study
