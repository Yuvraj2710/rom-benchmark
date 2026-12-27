"""The models of version 1.0.0 on test runs that played no part in v1.0.0.

The claims were written down before the new runs were generated.
"""

import numpy as np

from rom_benchmark.comparison import SURROGATES, TASKS, collect, leader, linear_row, typical, worst
from rom_benchmark.results import REPO, read_results
from rom_benchmark.tables import COLUMNS, _cell, _describe, _seeds_cell, replace_block

NEW = {
    "test_interpolation": "new_test_interpolation",
    "test_extrapolation": "new_test_extrapolation",
}
# Found in v1.0.0 by looking at test errors, so this claim needs new runs most.
FINER = {"points": 192, "steps_per_save": 1}
INSIDE = [key for key in TASKS if key[0] == "test_interpolation"]
BELOW = [key for key in TASKS if key[0] == "test_extrapolation"]
L2 = "relative_l2"


def retest():
    """Errors on the new splits of every model that v1.0.0 reports."""
    # Only the measurement needs these, and PyTorch is optional for the tables.
    from rom_benchmark.coarse import predict_coarse
    from rom_benchmark.datasets import load_split
    from rom_benchmark.evaluation import LAST, PodGalerkin, _persistence, measure, predict_dmd
    from rom_benchmark.fno_evaluation import load_stepper
    from rom_benchmark.pod import project
    from rom_benchmark.training import predict

    tuned = read_results(REPO / "results/tuning_linear.json")["data"]
    config, rank = tuned["pod_galerkin"]["chosen"], tuned["dmd"]["chosen"]["rank"]
    runs = read_results(REPO / "results/training_fno.json")["data"]["runs"]
    matched = collect()[1]
    method = PodGalerkin()
    basis = method.model(config["rank"]).basis
    splits = {}
    for name in NEW.values():
        u, nu = load_split(name)
        u = np.asarray(u)
        splits[name] = {
            "pod_galerkin": measure(method.predict(u[:, 0], nu, config), u),
            "projection": measure(project(u, basis), u),
            "dmd": measure(predict_dmd(u[:, : LAST + 1], rank), u),
            "persistence": measure(_persistence(u), u),
            "fno": [measure(predict(load_stepper(run), u[:, 0], nu), u) for run in runs],
            "coarse": measure(predict_coarse(u[:, 0], nu, matched), u),
            "finer": measure(predict_coarse(u[:, 0], nu, FINER), u),
        }
        print(name, flush=True)
    return {"matched": matched, "finer": FINER, "splits": splits}


def first_table():
    """Results of v1.0.0 for each task, with the projection and the finer solver."""
    table = {key: dict(rows) for key, rows in collect()[0].items()}
    linear = read_results(REPO / "results/evaluation_linear.json")["data"]["splits"]
    entries = read_results(REPO / "results/coarse_solver.json")["data"]["entries"]
    finer = next(e["splits"] for e in entries if e["config"] == FINER)
    for (split, window), rows in table.items():
        rows["Projection"] = linear_row(linear[split]["projection"], window)
        rows["Finer solver"] = {"runs": [{m: finer[split][m][window] for m in COLUMNS}]}
    return table


def new_table(splits):
    """The same for the new test splits."""
    table = {}
    for split, window in TASKS:
        measured = splits[NEW[split]]
        rows = {
            "POD-Galerkin": linear_row(measured["pod_galerkin"], window),
            "FNO": {"runs": [linear_row(m, window)["runs"][0] for m in measured["fno"]]},
        }
        if window == "(T, 2T]":
            rows["DMD"] = linear_row(measured["dmd"], window)
        rows["Coarse solver"] = linear_row(measured["coarse"], window)
        rows["Finer solver"] = linear_row(measured["finer"], window)
        rows["Projection"] = linear_row(measured["projection"], window)
        table[split, window] = rows
    return table


def _surrogates(rows):
    return [rows[s] for s in SURROGATES if s in rows]


def claims(table):
    """The main statements of v1.0.0, and whether a table supports each one."""
    def median(key, method):
        return typical(table[key][method], L2)

    return {
        "Inside the training range, the solver with 96 points has a lower typical error than "
        "POD-Galerkin and the FNO": all(
            median(key, "Coarse solver") < median(key, s)
            for key in INSIDE for s in ("POD-Galerkin", "FNO")
        ),
        "The solver with 192 points has a lower median and maximum than every surrogate, for "
        "every error and task": all(
            statistic(rows["Finer solver"], metric) < min(statistic(s, metric) for s in _surrogates(rows))
            for rows in table.values() for metric in COLUMNS for statistic in (typical, worst)
        ),
        "POD-Galerkin has the lowest typical error of the surrogates in all tasks but one": all(
            leader(table[key], L2) == "POD-Galerkin" for key in (*INSIDE, BELOW[1])
        ),
        "Below the training range on [0, T], the FNO has the lowest typical error of the "
        "surrogates": leader(table[BELOW[0]], L2) == "FNO",
        "Inside the training range, the FNO has the lowest typical error of the front position": all(
            leader(table[key], "front") == "FNO" for key in INSIDE
        ),
        "Below the training range, the typical errors of POD-Galerkin and the FNO are more than "
        "ten times larger": all(
            median(low, s) > 10 * median(inside, s)
            for inside, low in zip(INSIDE, BELOW) for s in ("POD-Galerkin", "FNO")
        ),
        "The typical error of POD-Galerkin is at most 1.3 times that of the projection": all(
            median(key, "POD-Galerkin") <= 1.3 * median(key, "Projection") for key in TASKS
        ),
    }  # fmt: skip


def _error(row):
    summaries = [run[L2] for run in row["runs"]]
    return _seeds_cell(summaries) if len(summaries) > 1 else _cell(summaries[0])


def error_table(first, new, names):
    lines = ["| Task | Method | First test runs | New test runs |", "|---|---|---|---|"]
    for key, task in TASKS.items():
        for method, row in new[key].items():
            if method != "Projection":
                cells = f"{_error(first[key][method])} | {_error(row)}"
                lines.append(f"| {task} | {names.get(method, method)} | {cells} |")
    return "\n".join(lines)


def claim_table(first, new):
    lines = ["| Claim | First test runs | New test runs |", "|---|---|---|"]
    word = {True: "holds", False: "**does not hold**"}
    for (claim, before), after in zip(claims(first).items(), claims(new).values(), strict=True):
        lines.append(f"| {claim} | {word[before]} | {word[after]} |")
    return "\n".join(lines)


def retest_page(text):
    data = read_results(REPO / "results/retest.json")["data"]
    first, new = first_table(), new_table(data["splits"])
    names = {"Coarse solver": _describe(data["matched"]), "Finer solver": _describe(data["finer"])}
    text = replace_block(text, "claims", claim_table(first, new))
    return replace_block(text, "errors", error_table(first, new, names))
