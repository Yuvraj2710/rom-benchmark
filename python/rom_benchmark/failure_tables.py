"""Tables of docs/failures.md, from results/failure_analysis.json."""

import numpy as np

from rom_benchmark.results import REPO, read_results
from rom_benchmark.tables import SPLITS, replace_block

LATE = "(T, 2T]"
EARLY = "[0, T]"
METHODS = {"pod_galerkin": "POD-Galerkin", "fno": "FNO", "dmd": "DMD", "coarse": "Coarse solver"}
BINS = [0, 4, 7, 11, 15, 20, 40]


def load_study():
    return read_results(REPO / "results/failure_analysis.json")["data"]


def errors_of(split, method, window):
    """Error of each run, averaged over seeds for the FNO."""
    errors = split["errors"][method]
    if method == "fno":
        return np.mean([seed[window] for seed in errors], axis=0)
    return np.array(errors[window])


def rank_correlation(a, b):
    ranks = [np.argsort(np.argsort(x)) for x in (a, b)]
    return float(np.corrcoef(*ranks)[0, 1])


def _table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|---" * len(header) + "|"]
    return "\n".join([*lines, *("| " + " | ".join(map(str, row)) + " |" for row in rows)])


def worst_table(study, count=5):
    rows = []
    for method, label in METHODS.items():
        cells = []
        for split in SPLITS:
            errors = errors_of(study["splits"][split], method, LATE)
            nu = study["splits"][split]["nu"]
            worst = np.argsort(errors)[::-1][:count]
            cells.append(", ".join(f"{i} ({nu[i]:.3f}): {errors[i]:.1e}" for i in worst))
        rows.append((label, *cells))
    return _table(("Method", *SPLITS.values()), rows)


def _spread(values):
    low, middle, high = np.quantile(values, [0, 0.5, 1])
    return f"{middle:.2f} ({low:.2f} to {high:.2f})"


def linear_evidence(study):
    rows = []
    for split, label in SPLITS.items():
        data = study["splits"][split]
        dmd = errors_of(data, "dmd", LATE)
        ratio = dmd / data["dmd_subspace"]
        galerkin = [errors_of(data, "pod_galerkin", w) / data["projection"][w] for w in (EARLY, LATE)]
        rows.append((
            label, *map(_spread, galerkin), _spread(ratio),
            f"{rank_correlation(dmd, data['dmd_subspace']):.2f}",
            f"{np.sum(ratio > 2)} of {len(ratio)}",
        ))  # fmt: skip
    header = (
        "Viscosity", f"POD-Galerkin over projection, {EARLY}", f"POD-Galerkin over projection, {LATE}",
        "DMD over projection on seen snapshots", "Rank correlation of the two", "DMD runs with a ratio above 2",
    )  # fmt: skip
    return _table(header, rows)


def map_evidence(study):
    rows = []
    for split, label in SPLITS.items():
        data = study["splits"][split]
        seen, late = np.array(data["dmd_map_error"]).T
        errors = errors_of(data, "dmd", LATE)
        two = np.argsort(errors)[::-1][:2]
        growing = np.sum(np.array(data["dmd_largest_eigenvalue"]) > 1 + 1e-9)
        rows.append((
            label, f"{np.median(seen):.1e}", f"{np.median(late):.1e}",
            ", ".join(f"run {i}: {late[i]:.1e}" for i in two),
            f"{growing} of {len(errors)}",
            f"{rank_correlation(errors, data['dmd_largest_eigenvalue']):.2f}",
        ))  # fmt: skip
    header = (
        "Viscosity", "Median map error, seen times", "Median map error, later times",
        "Two worst runs, later times", "Runs with a growing mode",
        "Rank correlation of error and largest eigenvalue",
    )  # fmt: skip
    return _table(header, rows)


def steepness_table(study):
    groups = {
        split: (
            np.array(study["splits"][split]["steepest"][EARLY]),
            errors_of(study["splits"][split], "fno", EARLY),
        )
        for split in SPLITS
    }
    rows = []
    for low, high in zip(BINS, BINS[1:]):
        cells = []
        for slopes, errors in groups.values():
            inside = errors[(slopes > low) & (slopes <= high)]
            cells.append(f"{np.median(inside):.1e} ({len(inside)} runs)" if len(inside) else "no runs")
        rows.append((f"{low} to {high}", *cells))
    return _table(("Largest slope of the run", *SPLITS.values()), rows)


def swap_table(study):
    names = {"test_interpolation": "inside the range", "test_extrapolation": "below the range"}
    rows = []
    for field, label in names.items():
        cells = [f"{study['swap'][f'{field} field, {nu} viscosity']:.1e}" for nu in names]
        rows.append((f"Fields of runs {label}", *cells))
    return _table(("", *(f"Step with viscosity {n}" for n in names.values())), rows)


def fno_facts(study):
    data = study["splits"]["test_extrapolation"]
    slopes, limit = np.array(data["steepest"][EARLY]), study["training_steepest"]
    errors = errors_of(data, "fno", EARLY)
    worst = np.argsort(errors)[::-1][:10]
    left = np.array([
        np.array(left)[np.argsort(seed[EARLY])[::-1][:10]]
        for left, seed in zip(data["fno_refit"]["error_left"], data["errors"]["fno"])
    ])  # fmt: skip
    ratio = np.array(data["fno_error_over_sum_of_steps"])
    return (
        f"The largest slope in the training data is {limit:.1f}. Below the training range of "
        f"viscosity, {np.sum(slopes > limit)} of {len(slopes)} runs exceed it, among them "
        f"{np.sum(slopes[worst] > limit)} of the 10 worst runs. The best factor on the viscosity "
        f"leaves {left.min():.0%} to {left.max():.0%} of the error in the 10 worst runs of each "
        f"seed. The error at T is {ratio.min():.2f} to {ratio.max():.2f} times the sum of the "
        f"one-step errors before it."
    )


def failures_page(text):
    """The page docs/failures.md with its tables filled in."""
    study = load_study()
    blocks = {
        "worst": worst_table(study), "linear": linear_evidence(study), "map": map_evidence(study),
        "steepness": steepness_table(study), "swap": swap_table(study), "facts": fno_facts(study),
    }  # fmt: skip
    for name, content in blocks.items():
        text = replace_block(text, name, content)
    return text
