"""Markdown tables written from results files into marked places in the docs."""

from rom_benchmark.results import REPO, read_results

SPLITS = {"test_interpolation": "Interpolation", "test_extrapolation": "Extrapolation"}
COLUMNS = {
    "relative_l2": "Relative L2", "energy": "Energy", "slope": "Largest slope",
    "front": "Front position",
}  # fmt: skip
METHODS = {
    "pod_galerkin": "POD-Galerkin", "projection": "Projection (best possible)",
    "dmd": "DMD", "persistence": "Field at T held fixed",
}  # fmt: skip


def _cell(summary):
    """Median and maximum over runs, and the broken runs if there are any."""
    numbers = ["infinite" if summary[k] is None else f"{summary[k]:.1e}" for k in ("median", "max")]
    text = " / ".join(numbers)
    return f"{text} ({summary['broken']} broken)" if summary["broken"] else text


def error_table(data, window, methods):
    rows = [
        "| Viscosity | Method | " + " | ".join(COLUMNS.values()) + " |",
        "|---" * (2 + len(COLUMNS)) + "|",
    ]
    for split, split_label in SPLITS.items():
        for method in methods:
            measured = data["splits"][split][method]["windows"]
            cells = [_cell(measured[metric][window]) for metric in COLUMNS]
            rows.append(f"| {split_label} | {METHODS[method]} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def replace_block(text, name, content):
    """Put content between the markers for this name, which must exist once."""
    start, end = f"<!-- begin {name} -->", f"<!-- end {name} -->"
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError(f"expected one block named {name}")
    before, rest = text.split(start)
    return f"{before}{start}\n{content}\n{end}{rest.split(end)[1]}"


def linear_results_page(text):
    """The page docs/linear_results.md with its tables filled in."""
    data = read_results(REPO / "results/evaluation_linear.json")["data"]
    chosen = data["chosen"]
    settings = (
        f"POD-Galerkin: rank {chosen['pod_galerkin']['rank']}, "
        f"damping {chosen['pod_galerkin']['damping']:g}. DMD: rank {chosen['dmd']['rank']}."
    )
    text = replace_block(text, "chosen", settings)
    text = replace_block(text, "early", error_table(data, "[0, T]", ["pod_galerkin", "projection"]))
    return replace_block(text, "late", error_table(data, "(T, 2T]", list(METHODS)))
