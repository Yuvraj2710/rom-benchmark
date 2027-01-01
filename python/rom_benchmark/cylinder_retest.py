"""The cylinder results of version 1.2.0 on test runs that played no part in them.

The claims were written down before the new runs were generated. docs/cylinder_retest.md.
"""

import numpy as np

from rom_benchmark.cylinder_comparison import matched, ranks, scores, solver_name
from rom_benchmark.cylinder_data import NEW, SPLITS, reynolds_numbers
from rom_benchmark.cylinder_design import start
from rom_benchmark.cylinder_evaluation import TEST_SPLITS, evaluate
from rom_benchmark.cylinder_tables import (
    ERRORS, SPLIT_NAMES, _data, _rows, error_row, seeds_cell,
)  # fmt: skip
from rom_benchmark.results import REPO
from rom_benchmark.tables import replace_block

RESULTS = REPO / "results/cylinder_retest.json"
INSIDE, ABOVE = TEST_SPLITS
NEW_NAMES = dict(zip(TEST_SPLITS, NEW, strict=True))


def retest():
    """Errors of every model of v1.2.0 on the new splits. Nothing is fitted or tuned again."""
    # Only the measurement needs these, and PyTorch is optional for the tables.
    from rom_benchmark import cylinder_fno_search, cylinder_linear
    from rom_benchmark.cylinder_coarse import predictor

    config = matched(scores()["POD-Galerkin"])["config"]
    tuned = _data("cylinder_tuning_linear")
    chosen = {method: tuned[method]["chosen"] for method in ("pod_galerkin", "dmd")}
    fno = cylinder_fno_search.final_test(_data("cylinder_training_fno")["runs"], names=NEW)
    print("fno", flush=True)
    linear = cylinder_linear.final_test(chosen, NEW)
    print("linear", flush=True)
    return {
        "linear": linear["splits"], "fno": fno["splits"],
        "solver": {"config": config, "splits": {name: evaluate(name, predictor(config)) for name in NEW}},
    }  # fmt: skip


def table(linear, fno, solver, names):
    """For each split the Reynolds numbers, and for each method one record per seed or model."""
    return {
        split: {
            "reynolds": reynolds_numbers(name),
            "change": _change(name),
            "POD-Galerkin": [linear[name]["pod_galerkin"]],
            "FNO": fno[name]["seeds"],
            "DMD": [linear[name]["dmd"]],
            "Coarse solver": [solver[name]],
            "Projection": [linear[name]["projection"]],
        }
        for split, name in names.items()
    }


def _change(name):
    """How far each run is from the Reynolds number that its start field was made at."""
    before = [start(SPLITS[name]["stream"], i)[0] for i in range(SPLITS[name]["count"])]
    return np.abs(reynolds_numbers(name) - before)


def first_table():
    """The published results."""
    linear, fno = (_data(f"cylinder_evaluation_{name}")["splits"] for name in ("linear", "fno"))
    solver = matched(scores()["POD-Galerkin"])["splits"]
    solver = {name: {"errors": errors} for name, errors in solver.items()}
    return table(linear, fno, solver, {name: name for name in TEST_SPLITS})


def new_table(data):
    return table(data["linear"], data["fno"], data["solver"]["splits"], NEW_NAMES)


def _values(records, metric, key):
    return [np.inf if r["errors"][metric][key] is None else r["errors"][metric][key] for r in records]


def typical(records, metric):
    """Median over the runs, averaged over the seeds if there are several."""
    return float(np.mean(_values(records, metric, "median")))


def worst(records, metric):
    return max(_values(records, metric, "max"))


def below(first, second, metric):
    """Whether the first method is better by more than two standard deviations over seeds."""
    medians = [_values(records, metric, "median") for records in (first, second)]
    spread = max(np.std(m, ddof=1) if len(m) > 1 else 0.0 for m in medians)
    return bool(typical(second, metric) - typical(first, metric) > 2 * spread)


def correlation(rows, method, window, key):
    """Rank correlation over the runs of the error with a property of the run."""
    errors = [[np.inf if e is None else e for e in r["runs"][window]] for r in rows[method]]
    return float(np.corrcoef(ranks(rows[key]), ranks(np.mean(errors, axis=0)))[0, 1])


def claims(results):
    """The main statements of v1.2.0, and whether a set of results supports each one."""
    inside, above = results[INSIDE], results[ABOVE]
    surrogates = ("POD-Galerkin", "FNO")
    low = inside["reynolds"] < 70

    def largest_lift_error_is_low(seed):
        errors = np.array([np.inf if e is None else e for e in seed["runs"]["lift"]])
        return bool(errors[low].max() > errors[~low].max())

    return {
        "Inside the training range, the typical velocity errors of POD-Galerkin and the FNO are at "
        "most 5 percent of the fluctuations, rounded to whole percent": all(
            typical(inside[s], w) < 0.055 for s in surrogates for w in ("early", "late")
        ),
        "The matched solver has a lower median and maximum than POD-Galerkin and the FNO, for every "
        "error, inside and above the range": all(
            statistic(rows["Coarse solver"], metric) < statistic(rows[s], metric)
            for rows in (inside, above) for s in surrogates for metric in ERRORS
            for statistic in (typical, worst)
        ),
        "Inside the range, POD-Galerkin has the lower typical velocity error up to T and the FNO "
        "after it": below(inside["POD-Galerkin"], inside["FNO"], "early")
        and below(inside["FNO"], inside["POD-Galerkin"], "late"),
        "Inside the range, POD-Galerkin has the lower typical errors of mean drag and lift": all(
            below(inside["POD-Galerkin"], inside["FNO"], metric) for metric in ("drag", "lift")
        ),
        "Above the range on (T, 2T], the typical velocity errors of both are more than ten times "
        "those inside": all(typical(above[s], "late") > 10 * typical(inside[s], "late") for s in surrogates),
        "Above the range on (T, 2T], POD-Galerkin is typically worse than the mean flow and the FNO "
        "is not": typical(above["POD-Galerkin"], "late") > 1 > typical(above["FNO"], "late"),
        "Above the range, the FNO has the better shedding frequency and the worse lift": below(
            above["FNO"], above["POD-Galerkin"], "strouhal"
        ) and below(above["POD-Galerkin"], above["FNO"], "lift"),
        "Above the range, the typical velocity error of the projection is less than a fifth of that "
        "of POD-Galerkin": all(
            typical(above["Projection"], w) < typical(above["POD-Galerkin"], w) / 5 for w in ("early", "late")
        ),
        "DMD, which has seen the run up to T, has the lowest typical velocity error of the three "
        "after it": all(below(rows["DMD"], rows[s], "late") for rows in (inside, above) for s in surrogates),
        "No prediction of the three methods blows up": all(
            record["errors"][w]["broken"] == 0
            for rows in (inside, above) for s in (*surrogates, "DMD") for record in rows[s]
            for w in ("early", "late")
        ),
        "In every seed, the largest lift error of the FNO inside the range is at Re below 70": all(
            map(largest_lift_error_is_low, inside["FNO"])
        ),
        "The error of DMD rises with the change of the Reynolds number at the start: rank "
        "correlation above 0.5 inside and above the range": all(
            correlation(rows, "DMD", "late", "change") > 0.5 for rows in (inside, above)
        ),
        "Inside the range, the same holds on [0, T] for the FNO and not for POD-Galerkin": correlation(
            inside, "FNO", "early", "change"
        ) > 0.5 > correlation(inside, "POD-Galerkin", "early", "change"),
    }  # fmt: skip


def claim_table(first, new=None):
    """Without new results, the column says that they are missing."""
    word = {True: "holds", False: "**does not hold**", None: "not measured yet"}
    after = claims(new) if new else {}
    rows = [[claim, word[holds], word[after.get(claim)]] for claim, holds in claims(first).items()]
    return _rows(["Claim", "First test runs", "New test runs"], rows)


def retest_page(text):
    data = _data(RESULTS.stem) if RESULTS.exists() else None
    return replace_block(text, "claims", claim_table(first_table(), new_table(data) if data else None))
