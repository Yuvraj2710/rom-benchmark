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


def fno_tuning_table(data):
    """Every configuration tried, best score first."""
    pairs = zip(data["fno"]["trials"], data["fno"]["training"], strict=True)
    # A failed configuration has no score and belongs at the end.
    ordered = sorted(pairs, key=lambda p: (p[0]["score"] is None, p[0]["score"] or 0))
    rows = [
        "| Width | Modes | Layers | Learning rate | Epochs | Parameters | Score | Training time (s) |",
        "|---" * 8 + "|",
    ]
    for trial, training in ordered:
        c = trial["config"]
        score = "failed" if trial["score"] is None else f"{trial['score']:.2e}"
        rows.append(
            f"| {c['width']} | {c['modes']} | {c['layers']} | {c['rate']:g} | {c['epochs']} "
            f"| {training['parameters']} | {score} | {training['seconds']:.0f} |"
        )
    return "\n".join(rows)


def fno_page(text):
    """The page docs/fno.md with its tuning results filled in."""
    results = read_results(REPO / "results/tuning_fno.json")
    data, hardware = results["data"], results["provenance"]["hardware"]
    c, load = data["fno"]["chosen"], data["load_average"]
    settings = (
        f"Chosen: width {c['width']}, {c['modes']} modes, {c['layers']} layers, "
        f"learning rate {c['rate']:g}, {c['epochs']} epochs. The search took "
        f"{data['fno']['seconds'] / 3600:.1f} hours on the GPU of an {hardware['cpu']}. "
        f"The load average was {load['before']:.0f} before and {load['after']:.0f} after it, "
        f"on {hardware['logical_cores']} cores."
    )
    text = replace_block(text, "fno chosen", settings)
    return replace_block(text, "fno tuning", fno_tuning_table(data))
