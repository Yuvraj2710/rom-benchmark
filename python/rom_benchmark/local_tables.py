"""The tables of docs/local_bases.md."""

from rom_benchmark.comparison import TASKS
from rom_benchmark.results import REPO, read_results
from rom_benchmark.retest import NEW
from rom_benchmark.tables import COLUMNS, SPLITS, _cell, _range, replace_block


def _data(name):
    return read_results(REPO / f"results/{name}.json")["data"]


def _wins(first, second):
    """Runs in which the first model has the lower error. A broken run never wins."""
    def value(x):
        return float("inf") if x is None else x

    return sum(value(a) < value(b) for a, b in zip(first, second, strict=True))


def search_table(search):
    rows = [
        "| Groups | Ranks, smooth to steep | Score, all viscosities | Operations (millions) "
        "| Score, low viscosity |",
        "|---" * 5 + "|",
    ]
    trials = [search["published"], *search["trials"]]
    low = {str(t["config"]): t["score"] for t in trials if t["data"] == "low"}
    for t in trials:
        if t["data"] != "all":
            continue
        second = low.get(str(t["config"]), "not measured")
        cells = ["failed" if x is None else x if isinstance(x, str) else f"{x:.1e}"
                 for x in (t["score"], second)]  # fmt: skip
        name = str(t["config"]["groups"])
        if t is search["published"]:
            name += " (version 1.0.0)"
        if t["config"] == search["chosen"]:
            name = f"**{name}** (chosen)"
        ranks = ", ".join(map(str, t["ranks"]))
        rows.append(f"| {name} | {ranks} | {cells[0]} | {t['operations'] / 1e6:.0f} | {cells[1]} |")
    return "\n".join(rows)


def error_table(splits, solvers):
    rows = [
        "| Task | Error | Version 1.0.0 | Separate bases | One Fourier basis | 96 points | 192 points "
        "| Separate bases better than version 1.0.0 | Better than Fourier |",
        "|---" * 9 + "|",
    ]
    for (split, window), task in TASKS.items():
        models = splits[NEW[split]]
        both = {**models, **solvers[NEW[split]]}
        for metric, name in COLUMNS.items():
            cells = [_cell(both[m]["windows"][metric][window])
                     for m in ("published", "chosen", "fourier", "coarse", "finer")]  # fmt: skip
            runs = {m: models[m]["runs"][metric][window] for m in ("published", "chosen", "fourier")}
            count = len(runs["chosen"])
            for other in ("published", "fourier"):
                cells.append(f"{_wins(runs['chosen'], runs[other])} of {count}")
            rows.append(f"| {task} | {name} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def use_table(splits):
    groups = len(splits[NEW["test_interpolation"]]["chosen"]["time_in_group"])
    rows = [
        "| Viscosity | " + " | ".join(f"Group {g + 1}" for g in range(groups))
        + " | Switches per run | Operations (millions) |",
        "|---" * (groups + 3) + "|",
    ]  # fmt: skip
    for split, label in SPLITS.items():
        model = splits[NEW[split]]["chosen"]
        cells = [f"{100 * share:.0f}%" for share in model["time_in_group"]]
        switches = sum(model["switches"]) / len(model["switches"])
        cells += [f"{switches:.1f}", f"{model['operations']['mean'] / 1e6:.0f}"]
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def time_table(costs):
    def row(name, timings):
        return f"| {name} | {_range([1e3 * t['median'] for t in timings], '.1f')} |"

    models = [c["models"] for c in costs]
    return "\n".join([
        "| Method | Time per run (ms) |", "|---|---|",
        row("POD-Galerkin, version 1.0.0", [m["published"]["online"] for m in models]),
        row("POD-Galerkin, separate bases", [m["chosen"]["online"] for m in models]),
        row("96 points", [c["coarse"]["96"] for c in costs]),
        row("192 points", [c["coarse"]["192"] for c in costs]),
    ])  # fmt: skip


def local_bases_page(text):
    search, test = _data("search_local_bases"), _data("evaluation_local_bases")
    if test["chosen"] != search["chosen"]:
        raise ValueError("the tested model is not the chosen one")
    paths = sorted((REPO / "results/cost_local_bases").glob("*.json"))
    costs = [read_results(path)["data"] for path in paths]
    blocks = {
        "search": search_table(search),
        "test": error_table(test["splits"], _data("retest")["splits"]),
        "use": use_table(test["splits"]),
        "time": time_table(costs),
    }
    for name, content in blocks.items():
        text = replace_block(text, name, content)
    return text
