"""The tables of docs/learned_correction.md. They do not need PyTorch."""

from rom_benchmark.benchmark import STORED_POINTS
from rom_benchmark.comparison import TASKS
from rom_benchmark.datasets import SAVES
from rom_benchmark.improved_fno import verdict
from rom_benchmark.operations import COMPLEX_PRODUCT, full_solver, transform
from rom_benchmark.results import REPO, read_results
from rom_benchmark.retest import NEW
from rom_benchmark.tables import COLUMNS, _cell, _range, _seeds_cell, replace_block

PLAIN = ("96", "128", "144", "160", "192")
MAJORITY = 3  # of the five machines


def _number(value):
    return "failed" if value is None else f"{value:.1e}"


def _name(config):
    treatment = "divided by viscosity" if config["scaled"] else "filters depend on viscosity"
    text = f"{config['form'].capitalize()}, {treatment}"
    steps = config["unroll"]
    return text + (f", {steps} step{'s' * (steps > 1)}" if steps else "")


def round_one_table(search):
    lines = [
        "| Form | Score, all viscosities | Exact lower wavenumbers, below 0.04 |",
        "|---" * 3 + "|",
    ]
    for t in search["trials"]:
        if not t["config"]["unroll"]:
            cells = _number(t["score"]), _number(t["exact_input"]["low"])
            lines.append(f"| {_name(t['config'])} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def search_table(search):
    """Rounds 2 and 3, after the controls."""
    lines = ["| Model | Score, all viscosities | Score, low viscosity |", "|---" * 3 + "|"]
    both = search["references"]
    for key in (*PLAIN, "formula"):
        name = "Formula, no training" if key == "formula" else f"{key} points"
        cells = [_number(both[data][key]["score"]) for data in ("all", "low")]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    inside = [t for t in search["trials"] if t["config"]["unroll"]]
    low = {_name(t["config"]): t["score"] for t in inside if t["data"] == "low"}
    for t in inside:
        if t["data"] == "all":
            name = _name(t["config"])
            second = _number(low[name]) if name in low else "not measured"
            label = f"**{name}** (chosen)" if t["config"] == search["chosen"] else name
            lines.append(f"| {label} | {_number(t['score'])} | {second} |")
    return "\n".join(lines)


def _models(splits, split, window):
    """Every model of one task in the form that the verdict works with."""
    found = splits[NEW[split]]

    def row(measured):
        return {"runs": [{m: windows[m][window] for m in COLUMNS} for windows in measured]}

    return {
        **{n: row([found["plain"][n]]) for n in PLAIN},
        "formula": row([found["formula"]]), "learned": row(found["learned"]),
    }  # fmt: skip


def error_table(splits):
    lines = [
        "| Task | Error | " + " | ".join(f"{n} points" for n in PLAIN) + " | Formula | Learned |",
        "|---" * 9 + "|",
    ]
    for (split, window), task in TASKS.items():
        models = _models(splits, split, window)
        for metric, label in COLUMNS.items():
            cells = [_cell(models[k]["runs"][0][metric]) for k in (*PLAIN, "formula")]
            cells.append(_seeds_cell([run[metric] for run in models["learned"]["runs"]]))
            lines.append(f"| {task} | {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def verdict_table(splits):
    """What the learned correction is compared with every control."""
    lines = [
        "| Task | Error | " + " | ".join(f"Against {n} points" for n in PLAIN)
        + " | Against the formula |",
        "|---" * 8 + "|",
    ]  # fmt: skip
    for (split, window), task in TASKS.items():
        models = _models(splits, split, window)
        for metric, label in COLUMNS.items():
            cells = [verdict(models[k], models["learned"], metric) for k in (*PLAIN, "formula")]
            lines.append(f"| {task} | {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def machines_ahead(costs, name):
    """On how many machines a method is at least as fast as the learned correction."""
    return sum(c["online"][name]["median"] <= c["online"]["learned"]["median"] for c in costs)


def solvers_ahead(models, costs):
    """The plain solvers that are at least as fast and at least as accurate."""
    return [
        n for n in PLAIN
        if machines_ahead(costs, n) >= MAJORITY
        and verdict(models[n], models["learned"], "relative_l2") != "better"
    ]  # fmt: skip


def use_table(splits, costs):
    lines = ["| Task | Plain solvers at least as fast and as accurate | Useful |", "|---" * 3 + "|"]
    for (split, window), task in TASKS.items():
        ahead = solvers_ahead(_models(splits, split, window), costs)
        names = ", ".join(f"{n} points" for n in ahead) or "none"
        lines.append(f"| {task} | {names} | {'no' if ahead else 'yes'} |")
    return "\n".join(lines)


def time_table(costs, per_step):
    """Times on all machines, and the operations of one run."""
    lines = [
        "| Method | Time per run (ms) | Time relative to the learned correction "
        "| Machines on which it is at least as fast | Operations (millions) |",
        "|---" * 5 + "|",
    ]
    # Both factors of the formula are the same field, which is filtered and transformed once.
    saved = transform(128) + 31 * COMPLEX_PRODUCT
    names = {**{n: f"{n} points" for n in PLAIN}, "formula": "Formula", "learned": "Learned correction"}
    for key, name in names.items():
        own = [c["online"][key]["median"] for c in costs]
        ratio = [t / c["online"]["learned"]["median"] for t, c in zip(own, costs)]
        work = full_solver(int(key) if key in PLAIN else 96, 1, SAVES, STORED_POINTS)
        if key not in PLAIN:
            # One correction for the initial field and one per step.
            work += (SAVES + 1) * (per_step - (saved if key == "formula" else 0))
        cells = [
            _range([1e3 * t for t in own], ".2f"),
            "1" if key == "learned" else _range(ratio, ".2f"),
            "" if key == "learned" else f"{machines_ahead(costs, key)} of {len(costs)}",
            f"{work / 1e6:.1f}",
        ]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def learned_correction_page(text):
    def data(name):
        return read_results(REPO / f"results/{name}.json")["data"]

    search, training = data("search_learned_correction"), data("training_learned_correction")
    test = data("evaluation_learned_correction")
    runs = training["runs"]
    if any(run["config"] != search["chosen"] for run in runs):
        raise ValueError("the trained correction is not the chosen one")
    if [run["sha256"] for run in runs] != test["weights"]:
        raise ValueError("the evaluated weights are not those of the training record")
    paths = sorted((REPO / "results/cost_learned_correction").glob("*.json"))
    costs = [read_results(path)["data"] for path in paths]
    per_step = next(
        t["operations_per_step"] for t in search["trials"] if t["config"] == search["chosen"]
    )
    blocks = {
        "round one": round_one_table(search), "search": search_table(search),
        "test": error_table(test["splits"]), "verdict": verdict_table(test["splits"]),
        "use": use_table(test["splits"], costs), "time": time_table(costs, per_step),
    }  # fmt: skip
    for name, content in blocks.items():
        text = replace_block(text, name, content)
    return text
