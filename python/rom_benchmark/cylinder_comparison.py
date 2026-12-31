"""All methods on the cylinder flow, next to the results for the Burgers equation."""

import math

import numpy as np

from rom_benchmark import comparison, tables
from rom_benchmark.cylinder_coarse import work
from rom_benchmark.cylinder_data import SPLITS, T, reynolds_numbers
from rom_benchmark.cylinder_design import start
from rom_benchmark.cylinder_evaluation import TEST_SPLITS
from rom_benchmark.cylinder_tables import (
    ERRORS, SPLIT_NAMES, _data, _rows, coarse_entries, error_row, seeds_cell,
)  # fmt: skip
from rom_benchmark.results import REPO, read_results
from rom_benchmark.tables import _median, _range, replace_block


def load_costs():
    """One results file per machine."""
    return [read_results(path) for path in sorted((REPO / "results/cost_cylinder").glob("*.json"))]


def scores():
    """Validation scores of the chosen POD-Galerkin model and of the chosen FNO in the search."""
    trials = {
        "POD-Galerkin": _data("cylinder_tuning_linear")["pod_galerkin"]["trials"],
        "FNO": _data("cylinder_search_fno")["trials"],
    }
    return {name: min(t["score"] for t in ts if t["score"] is not None) for name, ts in trials.items()}


def matched(score):
    """The solver with the least work whose validation score is at most this one."""
    good = [e for e in coarse_entries() if e["score"] is not None and e["score"] <= score]
    return min(good, key=lambda e: work(e["config"]))


def solver_name(config):
    return f"{config['rings']} rings, {config['angles']} angles, {config['steps_per_save']} steps"


def _solver_seconds(data, config):
    return next(_median(e["online"]) for e in data["solvers"] if e["config"] == config)


def summary(data):
    """Costs of the chosen models on one machine, in seconds."""
    rank = _data("cylinder_tuning_linear")["pod_galerkin"]["chosen"]["rank"]
    model = next(e for e in data["pod_galerkin"] if e["rank"] == rank)
    reference, online = _median(data["reference"]["online"]), _median(model["online"])
    solver = _solver_seconds(data, matched(scores()["POD-Galerkin"])["config"])
    runs = data["training_runs"]
    # Equal steps, so the time of a run is proportional to its length, here with
    # the time before its start in which the start field is made.
    training = runs["count"] * reference * (runs["end_time"] + runs["before"]) / (2 * T)
    offline = training + _median(model["assembly"])
    return {
        "reference": reference, "solver": solver, "POD-Galerkin": online,
        "FNO": _median(data["fno"]["online"]), "DMD": _median(data["dmd"]["online"]),
        "training": training, "assembly": _median(model["assembly"]),
        "break_even": {
            name: math.ceil(offline / (full - online)) if online < full else None
            for name, full in (("reference", reference), ("solver", solver))
        },
    }  # fmt: skip


def _seconds(values):
    return _range(values, ".0f" if min(values) >= 10 else ".2g") + " s"


def _two_digits(value):
    """Without an exponent, unlike the format alone."""
    return f"{float(f'{value:.2g}'):g}"


def _factors(values):
    return f"{_two_digits(min(values))} to {_two_digits(max(values))}"


def needs_table(summaries):
    count = SPLITS["train"]["count"]
    solver = solver_name(matched(scores()["POD-Galerkin"])["config"])
    rows = [
        ("POD-Galerkin", f"{count} runs, equations", "start field, Reynolds number", "POD-Galerkin"),
        ("FNO", f"{count} runs", "start field, Reynolds number", "FNO"),
        ("DMD", "nothing", "the run up to T", "DMD"),
        (f"Coarse solver, {solver}", "equations", "start field, Reynolds number", "solver"),
        ("Reference solver", "equations", "start field, Reynolds number", "reference"),
    ]
    cells = []
    for name, before, given, key in rows:
        time = _seconds([s[key] for s in summaries])
        cells.append([name, before, given, time + (", plus the run up to T" if key == "DMD" else "")])
    return _rows(["Method", "Needs in advance", "Needs for a prediction", "Time per run"], cells)


def errors_table():
    linear, fno = (_data(f"cylinder_evaluation_{name}")["splits"] for name in ("linear", "fno"))
    match = matched(scores()["POD-Galerkin"])
    rows = []
    for split in TEST_SPLITS:
        seeds = [seed["errors"] for seed in fno[split]["seeds"]]
        methods = {
            "POD-Galerkin": error_row(linear[split]["pod_galerkin"]["errors"]),
            "FNO": [seeds_cell([seed[key] for seed in seeds]) for key in ERRORS],
            "DMD": error_row(linear[split]["dmd"]["errors"], True),
            "Coarse solver": error_row(match["splits"][split]),
        }
        rows += [[SPLIT_NAMES[split], name, *cells] for name, cells in methods.items()]
    return _rows(["Reynolds number", "Method", *ERRORS.values()], rows)


def match_table(costs, summaries):
    """Each surrogate against the solver of equal accuracy."""
    rows = []
    for method, score in scores().items():
        match = matched(score)
        solver = [_solver_seconds(cost["data"], match["config"]) for cost in costs]
        own = [s[method] for s in summaries]
        rows.append([
            method, f"{score:.3f}", solver_name(match["config"]), f"{match['score']:.3f}",
            _seconds(own), _seconds(solver), _factors([a / b for a, b in zip(solver, own)]),
        ])  # fmt: skip
    header = [
        "Surrogate", "Its score", "Matched coarse solver", "Its score", "Surrogate", "Coarse solver",
        "Speedup of the surrogate",
    ]  # fmt: skip
    return _rows(header, rows)


def machines_table(costs, summaries):
    keys = ("reference", "solver", "POD-Galerkin", "FNO", "DMD")
    rows = [
        [f"{i}: {cost['provenance']['hardware']['cpu']}", *(f"{s[key]:.3g}" for key in keys)]
        for i, (cost, s) in enumerate(zip(costs, summaries, strict=True), start=1)
    ]
    header = ["Machine", "Reference (s)", "Matched solver (s)", "POD-Galerkin (s)", "FNO (s)", "DMD (s)"]
    return _rows(header, rows)


def offline_table(summaries):
    def runs(value):
        return "never" if value is None else value

    rows = [
        [i, f"{s['training'] / 60:.0f}", f"{s['assembly']:.1f}", *map(runs, s["break_even"].values())]
        for i, s in enumerate(summaries, start=1)
    ]
    header = [
        "Machine", "Training runs (min)", "Assembly (s)", "Runs to break even with the reference",
        "Runs to break even with the matched solver",
    ]  # fmt: skip
    return _rows(header, rows)


def ranks_table(costs):
    best = {}
    for trial in _data("cylinder_tuning_linear")["pod_galerkin"]["trials"]:
        if trial["score"] is not None:
            rank = trial["config"]["rank"]
            best[rank] = min(trial["score"], best.get(rank, math.inf))
    rows = []
    for entries in zip(*(cost["data"]["pod_galerkin"] for cost in costs), strict=True):
        rank, own = entries[0]["rank"], [_median(e["online"]) for e in entries]
        match = matched(best[rank])["config"]
        speedups = [_solver_seconds(c["data"], match) / t for c, t in zip(costs, own)]
        rows.append([
            rank, f"{entries[0]['bytes'] / 1e6:.0f}", f"{best[rank]:.3f}", _seconds(own),
            solver_name(match), _factors(speedups),
        ])  # fmt: skip
    header = ["Rank", "Stored model (MB)", "Best score", "Time per run", "Matched coarse solver", "Speedup"]
    return _rows(header, rows)


def ranks(values):
    return np.argsort(np.argsort(values))


def change_of_reynolds(split):
    """How far the Reynolds number of each run is from the one that its start was made at."""
    before = [start(SPLITS[split]["stream"], i)[0] for i in range(SPLITS[split]["count"])]
    return np.abs(reynolds_numbers(split) - before)


def run_errors(split, method):
    """Velocity error of every run, for the FNO averaged over the seeds."""
    window = "late" if method == "DMD" else "early"
    if method == "FNO":
        seeds = _data("cylinder_evaluation_fno")["splits"][split]["seeds"]
        return np.mean([seed["runs"][window] for seed in seeds], axis=0)
    key = {"POD-Galerkin": "pod_galerkin", "DMD": "dmd"}[method]
    return np.array(_data("cylinder_evaluation_linear")["splits"][split][key]["runs"][window], float)


def worst_table():
    """Rank correlation of the errors with two properties of a run, and the worst run."""
    rows = []
    for split in TEST_SPLITS:
        reynolds, change = reynolds_numbers(split), change_of_reynolds(split)
        for method in ("POD-Galerkin", "FNO", "DMD"):
            errors = run_errors(split, method)
            together = [np.corrcoef(ranks(x), ranks(errors))[0, 1] for x in (reynolds, change)]
            worst = int(np.argmax(errors))
            rows.append([
                SPLIT_NAMES[split], method, *(f"{c:.2f}" for c in together),
                f"{errors[worst]:.2g}", f"{reynolds[worst]:.0f}", f"{change[worst]:.0f}",
            ])  # fmt: skip
    header = [
        "Reynolds number", "Method", "Correlation with Re", "Correlation with the change of Re",
        "Largest error", "Its Re", "Its change of Re",
    ]  # fmt: skip
    return _rows(header, rows)


def problems_table(costs, summaries):
    """The same three questions for both problems."""
    burgers, config = comparison.collect()
    old = [tables.cost_summary(cost["data"]) for cost in tables.load_costs()]
    solver = [tables._coarse_seconds(cost, config) for cost in tables.load_costs()]
    linear, fno = (_data(f"cylinder_evaluation_{name}")["splits"] for name in ("linear", "fno"))

    def cylinder_error(method, split):
        if method == "FNO":
            return np.mean([s["errors"]["early"]["median"] for s in fno[split]["seeds"]])
        return linear[split]["pod_galerkin"]["errors"]["early"]["median"]

    rows = []
    for method, key in (("POD-Galerkin", "online"), ("FNO", "fno")):
        inside, outside = (
            comparison.typical(burgers[s, "[0, T]"][method], "relative_l2") for s in TEST_SPLITS
        )
        rows.append([
            "Burgers", method, _factors([s["full"] / s[key] for s in old]),
            _factors([c / s[key] for c, s in zip(solver, old)]), _two_digits(outside / inside),
        ])  # fmt: skip
        inside, outside = (cylinder_error(method, s) for s in TEST_SPLITS)
        match = matched(scores()[method])["config"]
        equal = [_solver_seconds(c["data"], match) for c in costs]
        rows.append([
            "Cylinder", method, _factors([s["reference"] / s[method] for s in summaries]),
            _factors([c / s[method] for c, s in zip(equal, summaries)]), _two_digits(outside / inside),
        ])  # fmt: skip
    header = [
        "Problem", "Method", "Speedup over the reference", "Speedup over a solver of equal accuracy",
        "Error outside the training range over error inside",
    ]  # fmt: skip
    return _rows(header, rows)


def headline_table():
    """Typical velocity errors and time per run, for the front page."""
    summaries = [summary(cost["data"]) for cost in load_costs()]
    linear, fno = (_data(f"cylinder_evaluation_{name}")["splits"] for name in ("linear", "fno"))
    match = matched(scores()["POD-Galerkin"])

    def medians(errors_of):
        return [
            f"{np.mean([e[window]['median'] for e in errors_of(split)]):.2g}"
            for split in TEST_SPLITS for window in ("early", "late")
        ]  # fmt: skip

    galerkin = medians(lambda s: [linear[s]["pod_galerkin"]["errors"]])
    network = medians(lambda s: [seed["errors"] for seed in fno[s]["seeds"]])
    dmd = medians(lambda s: [linear[s]["dmd"]["errors"]])
    dmd[0] = dmd[2] = "not possible"
    solver = medians(lambda s: [match["splits"][s]])

    def time(key):
        return _seconds([s[key] for s in summaries])

    rows = [
        ["POD-Galerkin", *galerkin, time("POD-Galerkin")],
        ["FNO", *network, time("FNO")],
        ["DMD", *dmd, "needs the run up to T"],
        [f"Coarse solver, {match['config']['rings']} rings", *solver, time("solver")],
        ["Reference solver", *["reference"] * 4, time("reference")],
    ]
    header = [
        "Method", "Re in the training range, [0, T]", "Same, (T, 2T]", "Re above it, [0, T]",
        "Same, (T, 2T]", "Time per run",
    ]  # fmt: skip
    return _rows(header, rows)


def cylinder_comparison_page(text):
    """The page docs/cylinder_comparison.md with its tables filled in."""
    costs = load_costs()
    summaries = [summary(cost["data"]) for cost in costs]
    blocks = {
        "needs": needs_table(summaries), "errors": errors_table(),
        "match": match_table(costs, summaries), "machines": machines_table(costs, summaries),
        "offline": offline_table(summaries), "ranks": ranks_table(costs),
        "worst": worst_table(), "problems": problems_table(costs, summaries),
    }  # fmt: skip
    for name, content in blocks.items():
        text = replace_block(text, name, content)
    return text
