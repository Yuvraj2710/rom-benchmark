"""All methods on all tasks, collected from the results files."""

import numpy as np

from rom_benchmark.coarse import cheapest
from rom_benchmark.results import REPO, read_results
from rom_benchmark.tables import (
    COLUMNS, _cell, _coarse_seconds, _describe, _median, _range, _score_of, _seeds_cell,
    cost_summary, load_costs, replace_block,
)  # fmt: skip

TASKS = {
    ("test_interpolation", "[0, T]"): "Unseen field and viscosity",
    ("test_extrapolation", "[0, T]"): "Viscosity below the training range",
    ("test_interpolation", "(T, 2T]"): "Time beyond training",
    ("test_extrapolation", "(T, 2T]"): "Both",
}
SURROGATES = ("POD-Galerkin", "FNO", "DMD")
PERSISTENCE = "Field at T held fixed"


def growth(curve, window):
    """Factor by which the error changes from the middle to the end of a window.

    The curve holds the median error at every saved time of [0, 2T].
    """
    last = (len(curve) - 1) // 2
    middle, end = (last // 2, last) if window == "[0, T]" else (3 * last // 2, 2 * last)
    if curve[middle] is None or curve[end] is None:
        return float("inf")
    return curve[end] / curve[middle]


def linear_row(measured, window):
    windows = {metric: measured["windows"][metric][window] for metric in COLUMNS}
    return {"runs": [windows], "growth": [growth(measured["relative_l2_over_time"]["median"], window)]}


def _coarse(entry, split, window):
    errors = entry["median_error_at"][split]
    middle, end = errors[:2] if window == "[0, T]" else errors[2:]
    windows = {metric: entry["splits"][split][metric][window] for metric in COLUMNS}
    return {"runs": [windows], "growth": [end / middle]}


def collect():
    """For each task and method: errors of one model, or of one per seed."""
    def data(name):
        return read_results(REPO / f"results/{name}.json")["data"]

    linear, fno = data("evaluation_linear")["splits"], data("evaluation_fno")["splits"]
    match = cheapest(
        data("coarse_solver")["entries"], _score_of(data("tuning_linear")["pod_galerkin"])
    )
    table = {}
    for split, window in TASKS:
        seeds = [linear_row(m, window) for m in fno[split]["fno"]]
        rows = {
            "POD-Galerkin": linear_row(linear[split]["pod_galerkin"], window),
            "FNO": {key: [x for s in seeds for x in s[key]] for key in ("runs", "growth")},
        }
        # DMD and the held field start from the run itself, so on [0, T] they
        # predict nothing.
        if window == "(T, 2T]":
            rows["DMD"] = linear_row(linear[split]["dmd"], window)
            rows[PERSISTENCE] = linear_row(linear[split]["persistence"], window)
        rows["Coarse solver"] = _coarse(match, split, window)
        table[split, window] = rows
    return table, match["config"]


def typical(row, metric):
    """Median over runs, averaged over seeds if there are several."""
    medians = [run[metric]["median"] for run in row["runs"]]
    return float("inf") if None in medians else float(np.mean(medians))


def worst(row, metric):
    largest = [run[metric]["max"] for run in row["runs"]]
    return float("inf") if None in largest else max(largest)


def seed_spread(row, metric):
    medians = [run[metric]["median"] for run in row["runs"]]
    if len(medians) < 2 or None in medians:
        return 0.0
    return float(np.std(medians, ddof=1))


def leader(rows, metric):
    """The surrogate with the lowest median, or None if the lead is within the seeds.

    A lead must exceed two standard deviations over seeds of either method.
    """
    present = sorted((s for s in SURROGATES if s in rows), key=lambda s: typical(rows[s], metric))
    first, second = present[:2]
    gap = typical(rows[second], metric) - typical(rows[first], metric)
    spread = max(seed_spread(rows[s], metric) for s in (first, second))
    return first if gap > 2 * spread else None


def matrix(table):
    lines = [
        "| Task | Method | " + " | ".join(COLUMNS.values()) + " | Error growth |",
        "|---" * (len(COLUMNS) + 3) + "|",
    ]
    for key, task in TASKS.items():
        rows = table[key]
        best = {metric: leader(rows, metric) for metric in COLUMNS}
        for method, row in rows.items():
            cells = []
            for metric in COLUMNS:
                summaries = [run[metric] for run in row["runs"]]
                cell = _seeds_cell(summaries) if len(summaries) > 1 else _cell(summaries[0])
                median, rest = cell.split(" / ", 1)
                cells.append(f"**{median}** / {rest}" if method == best[metric] else cell)
            change = f"{np.mean(row['growth']):.2g}"
            lines.append(f"| {task} | {method} | " + " | ".join(cells) + f" | {change} |")
    return "\n".join(lines)


def requirements(costs, config):
    """What each method needs before and during a prediction."""
    summaries = [cost_summary(cost["data"]) for cost in costs]

    def milliseconds(values):
        form = ".0f" if min(values) >= 0.01 else ".1f"
        return _range([1e3 * v for v in values], form) + " ms"

    dmd = [_median(c["data"]["dmd"]["fit"]) + _median(c["data"]["dmd"]["online"]) for c in costs]
    rows = [
        ("POD-Galerkin", "256 runs, equations", "initial field, viscosity",
         milliseconds([s["online"] for s in summaries])),
        ("FNO", "256 runs", "initial field, viscosity", milliseconds([s["fno"] for s in summaries])),
        ("DMD", "nothing", "the run up to T",
         milliseconds(dmd) + " for fit and forecast, plus the run up to T"),
        (f"Coarse solver, {_describe(config)}", "equations", "initial field, viscosity",
         milliseconds([_coarse_seconds(c, config) for c in costs])),
    ]  # fmt: skip
    lines = ["| Method | Needs in advance | Needs for a prediction | Time per run |", "|---" * 4 + "|"]
    return "\n".join([*lines, *("| " + " | ".join(row) + " |" for row in rows)])


def comparison_page(text):
    """The page docs/comparison.md with its tables filled in."""
    table, config = collect()
    text = replace_block(text, "needs", requirements(load_costs(), config))
    return replace_block(text, "matrix", matrix(table))
