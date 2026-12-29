"""Tables of the pages about the cylinder flow."""

from rom_benchmark.cylinder_coarse import work
from rom_benchmark.cylinder_data import SPLITS
from rom_benchmark.cylinder_evaluation import TEST_SPLITS
from rom_benchmark.results import REPO, read_results
from rom_benchmark.tables import replace_block


def _data(name):
    return read_results(REPO / f"results/{name}.json")["data"]


def _rows(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|---" * len(header) + "|"]
    return "\n".join(lines + ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def resolution_table():
    first, second = _data("cylinder_design"), _data("cylinder_design_rings")
    numbers = first["resolution"]["reynolds"]
    rows = []
    for study, name, key, label, reference in (
        (first, "angles", "angles", "Angles", 256),
        (first, "time step", "dt", "Time step", 0.0025),
        (first, "rings", "rings", "Rings", 225),
        (second, "rings", "rings", "Rings", second["resolution"]["finest"]["rings"]),
    ):
        series = study["resolution"][name]
        for value, errors in zip(series[key], series["errors"], strict=True):
            cells = ["blows up" if e is None else f"{e:.3f}" for e in errors]
            rows.append([label, value, reference, *cells])
    return _rows(["Varied", "Value", "Compared with", *(f"Re = {n:g}" for n in numbers)], rows)


def splits_table():
    rows = []
    recorded = _data("cylinder_manifest")["splits"]
    for name in SPLITS:
        split = recorded[name]
        low, high = split["reynolds"]
        found = split["summary"]
        ranges = [f"{min(found[k]):.3f} to {max(found[k]):.3f}" for k in ("strouhal", "drag", "lift")]
        rows.append([f"`{name}`", split["count"], f"{low:g} to {high:g}", *ranges])
    header = ["Split", "Runs", "Reynolds numbers", "Strouhal number", "Mean drag", "Lift amplitude"]
    return _rows(header, rows)


def datasets_page(text):
    """The page docs/cylinder_datasets.md with its tables filled in."""
    text = replace_block(text, "resolution", resolution_table())
    return replace_block(text, "splits", splits_table())


def coarse_entries():
    """Every configuration of both studies, the least work first."""
    entries = [e for name in ("cylinder_coarse", "cylinder_coarse_finer") for e in _data(name)["entries"]]
    return sorted(entries, key=lambda e: work(e["config"]))


def front(entries):
    """Entries with a better score than all with less work."""
    kept, best = [], float("inf")
    for entry in entries:
        if entry["score"] is not None and entry["score"] < best:
            kept.append(entry)
            best = entry["score"]
    return kept


def error_cell(summary, form=".3f"):
    """Median and maximum over the runs, and the broken runs if there are any."""
    text = " / ".join("infinite" if summary[k] is None else f"{summary[k]:{form}}" for k in ("median", "max"))
    return f"{text} ({summary['broken']} broken)" if summary["broken"] else text


def coarse_table():
    rows = []
    for entry in front(coarse_entries()):
        c = entry["config"]
        cells = [error_cell(entry["splits"][n][w]) for n in TEST_SPLITS for w in ("early", "late")]
        rows.append([c["rings"], c["angles"], c["steps_per_save"], f"{entry['score']:.3f}", *cells])
    header = [
        "Rings", "Angles", "Steps per saved time", "Score", "Interpolation, [0, T]",
        "Interpolation, (T, 2T]", "Extrapolation, [0, T]", "Extrapolation, (T, 2T]",
    ]  # fmt: skip
    return _rows(header, rows)


def coarse_counts():
    entries = coarse_entries()
    failed = sum(e["score"] is None for e in entries)
    return f"Of {len(entries)} configurations, {failed} failed on the validation split."


def coarse_page(text):
    """The page docs/cylinder_coarse.md with its table filled in."""
    text = replace_block(text, "counts", coarse_counts())
    return replace_block(text, "front", coarse_table())


ERRORS = {
    "early": "Velocity, [0, T]", "late": "Velocity, (T, 2T]", "strouhal": "Strouhal number",
    "drag": "Mean drag", "lift": "Lift amplitude",
}  # fmt: skip
SPLIT_NAMES = {"test_interpolation": "Interpolation", "test_extrapolation": "Extrapolation"}
LINEAR = {
    "pod_galerkin": "POD-Galerkin", "projection": "Projection (best possible)",
    "dmd": "DMD", "held": "Field at T held fixed",
}  # fmt: skip
SEES_THE_RUN = ("dmd", "held")


def error_row(errors, forecast=False):
    """A forecast knows the run up to T, so it has no error there."""
    return ["given" if forecast and k == "early" else error_cell(errors[k], ".2g") for k in ERRORS]


def linear_table():
    splits = _data("cylinder_evaluation_linear")["splits"]
    rows = [
        [SPLIT_NAMES[split], label, *error_row(splits[split][method]["errors"], method in SEES_THE_RUN)]
        for split in TEST_SPLITS for method, label in LINEAR.items()
    ]  # fmt: skip
    return _rows(["Reynolds number", "Method", *ERRORS.values()], rows)


def tuning_table(record, row, column):
    """Scores of a search over two settings."""
    scores = {(t["config"][row], t["config"][column]): t["score"] for t in record["trials"]}
    first, second = (sorted({key[i] for key in scores}) for i in (0, 1))
    rows = [
        [a, *("failed" if scores[a, b] is None else f"{scores[a, b]:.3f}" for b in second)] for a in first
    ]
    return _rows([row.capitalize(), *(f"{column} {b:g}" for b in second)], rows)


def linear_page(text):
    """The page docs/cylinder_linear.md with its tables filled in."""
    tuned = _data("cylinder_tuning_linear")
    text = replace_block(text, "pod tuning", tuning_table(tuned["pod_galerkin"], "rank", "damping"))
    text = replace_block(text, "dmd tuning", tuning_table(tuned["dmd"], "rank", "start"))
    return replace_block(text, "errors", linear_table())
