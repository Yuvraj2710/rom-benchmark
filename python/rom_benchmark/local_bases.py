"""POD-Galerkin with one basis per group of steepness (docs/local_bases.md)."""

import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rom_benchmark.benchmark import SAVE_EVERY
from rom_benchmark.burgers import run_program
from rom_benchmark.datasets import SAVES
from rom_benchmark.evaluation import LAST
from rom_benchmark.galerkin import assemble
from rom_benchmark.metrics import derivative
from rom_benchmark.operations import STAGES, matrix_product, reduced_stage, transform
from rom_benchmark.pod import fourier_basis, pod, training_snapshots
from rom_benchmark.stability import ROM_DT
from rom_benchmark.tuning import score

PUBLISHED = {"groups": 1, "growth": 1.0}  # one basis of rank 81
RANK = 81
GROUPS = (2, 3, 4)
GROWTHS = (1.0, 1.7, 3.0)  # steepest rank over smoothest rank
MARGIN = 0.1
FINALISTS = 5
TIE = 1.2


def steepness(u):
    """Mean square of the second derivative over that of the first."""
    slope = derivative(u)
    return np.sum(derivative(slope) ** 2, axis=-1) / np.sum(slope**2, axis=-1)


def ranks(groups, growth):
    """Largest odd ranks whose mean work per stage is at most that of one basis."""
    factors = growth ** (np.arange(groups) / max(groups - 1, 1))
    best = None
    for smallest in range(1, RANK + 1, 2):
        # Rounded down to odd numbers, because the modes come nearly in pairs.
        candidate = [2 * int((smallest * f - 1) // 2 + 1e-9) + 1 for f in factors]
        if np.mean([reduced_stage(r) for r in candidate]) <= reduced_stage(RANK):
            best = candidate
    return best


@dataclass(frozen=True)
class LocalBases:
    models: list  # from smooth to steep
    limits: np.ndarray  # steepness between neighbours


def build(snapshots, config, fourier=False):
    """Groups of equal size, each with its own basis and reduced operators."""
    count = config["groups"]
    values = steepness(snapshots)
    order = np.argsort(values, kind="stable")
    parts = np.array_split(order, count)
    limits = np.array([(values[a[-1]] + values[b[0]]) / 2 for a, b in zip(parts, parts[1:])])
    models = []
    for part, rank in zip(parts, ranks(count, config["growth"])):
        if fourier:
            modes = fourier_basis(snapshots.shape[1], rank)
        else:
            modes = pod(snapshots[part])[0][:, :rank]
        models.append(assemble(modes))
    return LocalBases(models, limits)


def _solve(local, initial, nu, saves):
    steps = round(SAVE_EVERY / ROM_DT)
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)

        def save(label, array):
            np.save(folder / f"{label}.npy", np.ascontiguousarray(np.atleast_2d(array)))

        for g, model in enumerate(local.models):
            save(f"rates_{g}", model.rates)
            save(f"quadratic_{g}", model.quadratic)
            save(f"initial_{g}", initial @ model.basis)
            for to, other in enumerate(local.models):
                save(f"transfer_{g}_{to}", other.basis.T @ model.basis)
        if len(local.limits):
            save("limits", local.limits)
        save("steepness", steepness(initial))
        save("nu", np.asarray(nu, dtype="<f8"))
        output = folder / "output.npy"
        run_program("local_solve", folder, len(local.models), MARGIN, folder / "nu.npy", output,
                    ROM_DT, steps, saves)  # fmt: skip
        table = np.load(output).reshape(len(nu), saves + 1, -1)
    return table[..., 1:], table[..., 0].astype(int)


def predict(local, initial, nu, saves=SAVES):
    """Fields u[run, time, x] and the group used at every saved time."""

    def part(runs):
        return _solve(local, initial[runs], nu[runs], saves)

    # Each part is its own process. The runs are independent.
    with ThreadPoolExecutor(3) as pool:
        solved = list(pool.map(part, np.array_split(np.arange(len(nu)), min(3, len(nu)))))
    states, groups = (np.concatenate(x) for x in zip(*solved))
    fields = np.empty((*groups.shape, initial.shape[-1]))
    for g, model in enumerate(local.models):
        used = groups == g
        fields[used] = states[used][:, : model.rank] @ model.basis.T
    return fields, groups


def operations(local, groups, points):
    """Operations of each run, from the groups that it went through."""
    rank = np.array([m.rank for m in local.models])
    used = rank[groups]
    steps = round(SAVE_EVERY / ROM_DT)
    # The group of a saved time is the one that computed it.
    total = STAGES * steps * reduced_stage(used[:, 1:]).sum(axis=1)
    total = total + matrix_product(points, used).sum(axis=1)  # expansion to the grid
    total = total + matrix_product(used[:, 0], points)
    if len(rank) > 1:
        # Each check has two weighted sums of squares. For the initial field they
        # are taken on the grid, after three transforms for its two derivatives.
        total = total + 5 * used[:, :-1].sum(axis=1) + 3 * transform(points) + 4 * points
        before, after = used[:, :-1], used[:, 1:]
        moved = groups[:, :-1] != groups[:, 1:]
        total = total + np.where(moved, matrix_product(after, before), 0).sum(axis=1)
    return total


def first_step():
    return [{"groups": k, "growth": g} for k in GROUPS for g in GROWTHS]


def second_step(scored):
    """The published model and the best ones that tie with the lowest score."""
    limit = TIE * min(value for _, value in scored)
    ties = sorted((pair for pair in scored if pair[1] <= limit), key=lambda pair: pair[1])
    return [PUBLISHED, *[c for c, _ in ties if c != PUBLISHED][:FINALISTS]]


def choose(scored, low):
    """Lowest score at low viscosity among the models that tie on all viscosities."""

    def value(config):
        return next(v for c, v in scored if c == config)

    limit = TIE * min(v for _, v in scored)
    allowed = [pair for pair in low if value(pair[0]) <= limit]
    return min(allowed, key=lambda pair: (pair[1], value(pair[0])))[0]


def trial(config, snapshots, u, nu, data):
    """Score over (0, T] of one configuration, with what is needed to repeat it."""
    local = build(snapshots, config)
    prediction, groups = predict(local, u[:, 0], nu, LAST)
    value = score(prediction[:, 1:], u[:, 1:])
    record = {
        "config": config, "data": data, "score": value if np.isfinite(value) else None,
        "ranks": [m.rank for m in local.models], "limits": local.limits.tolist(),
        "operations": float(np.mean(operations(local, groups, u.shape[-1]))),
        "switches": float(np.mean(np.sum(np.diff(groups, axis=1) != 0, axis=1))),
        "runs_scored": len(nu),
    }  # fmt: skip
    print(record, flush=True)
    return record


def search(data):
    """Both steps of the search. data holds fitted and scored runs for each."""

    def run(configs, name):
        (seen, _), (u, nu) = data[name]
        snapshots = training_snapshots(seen)
        return [trial(config, snapshots, u, nu, name) for config in configs]

    def pairs(trials):
        return [(t["config"], np.inf if t["score"] is None else t["score"]) for t in trials]

    # The published model has its score from the first tuning. It is repeated
    # here to show that this program gives the same number.
    reference, *trials = run([PUBLISHED, *first_step()], "all")
    scored = pairs([reference, *trials])
    low = run(second_step(scored), "low")
    return {
        "published": reference, "trials": [*trials, *low], "margin": MARGIN,
        "chosen": choose(scored, pairs(low)),
    }  # fmt: skip
