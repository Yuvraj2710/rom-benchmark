"""Tables of the pages about the cylinder flow."""

from rom_benchmark.cylinder_data import SPLITS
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
