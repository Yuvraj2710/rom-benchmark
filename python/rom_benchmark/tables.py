"""Markdown tables written from results files into marked places in the docs."""

import math

import numpy as np

from rom_benchmark import operations
from rom_benchmark.benchmark import DT, POINTS, SAVE_EVERY, STORED_POINTS, T
from rom_benchmark.benchmark import SPLITS as SPLIT_SETTINGS
from rom_benchmark.coarse import cheapest, work
from rom_benchmark.results import REPO, read_results

SPLITS = {"test_interpolation": "Interpolation", "test_extrapolation": "Extrapolation"}
# The grid of training.py, repeated here so that the tables do not need PyTorch.
FNO_POINTS = 512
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


def _seeds_cell(summaries):
    """Mean and standard deviation over seeds of the median run, and the worst run of all."""
    medians, worst = ([s[key] for s in summaries] for key in ("median", "max"))
    broken = sum(s["broken"] for s in summaries)
    # A seed whose median run broke has no finite mean, and must not be left out.
    typical = (
        "infinite" if None in medians
        else f"{np.mean(medians):.1e} ± {np.std(medians, ddof=1):.0e}"
    )  # fmt: skip
    text = f"{typical} / " + ("infinite" if None in worst else f"{max(worst):.1e}")
    return f"{text} ({broken} broken)" if broken else text


def fno_error_table(data, linear, window, methods):
    """The table of the linear methods with one row for all FNO seeds in each split."""
    rows = error_table(linear, window, methods).splitlines()
    for position, (split, label) in enumerate(SPLITS.items()):
        seeds = [seed["windows"] for seed in data["splits"][split]["fno"]]
        cells = [_seeds_cell([seed[metric][window] for seed in seeds]) for metric in COLUMNS]
        rows.insert(
            2 + position * (len(methods) + 1), f"| {label} | FNO | " + " | ".join(cells) + " |"
        )
    return "\n".join(rows)


def fno_seeds_table(runs, data):
    rows = [
        "| Seed | Training time (s) | Load average before / after "
        "| Interpolation, [0, T] | Interpolation, (T, 2T] "
        "| Extrapolation, [0, T] | Extrapolation, (T, 2T] |",
        "|---" * 7 + "|",
    ]
    for i, run in enumerate(runs):
        cells = [
            _cell(data["splits"][split]["fno"][i]["windows"]["relative_l2"][window])
            for split in SPLITS for window in ("[0, T]", "(T, 2T]")
        ]  # fmt: skip
        load = run["load_average"]
        rows.append(
            f"| {run['seed']} | {run['seconds']:.0f} | {load['before']:.0f} / {load['after']:.0f} | "
            + " | ".join(cells) + " |"
        )  # fmt: skip
    return "\n".join(rows)


def fno_results_page(text):
    """The page docs/fno_results.md with its tables filled in."""
    training = read_results(REPO / "results/training_fno.json")
    runs, hardware = training["data"]["runs"], training["provenance"]["hardware"]
    data = read_results(REPO / "results/evaluation_fno.json")["data"]
    linear = read_results(REPO / "results/evaluation_linear.json")["data"]
    if [run["sha256"] for run in runs] != data["weights"]:
        raise ValueError("the evaluated weights are not those of the training record")
    c = runs[0]["config"]
    settings = (
        f"Width {c['width']}, {c['modes']} modes, {c['layers']} layers, learning rate {c['rate']:g}, "
        f"{c['epochs']} epochs, {runs[0]['parameters']} parameters. Training took "
        f"{np.mean([run['seconds'] for run in runs]) / 60:.0f} minutes per seed on average, "
        f"on the GPU of an {hardware['cpu']}."
    )
    early, late = ["pod_galerkin", "projection"], list(METHODS)
    blocks = {
        "chosen": settings,
        "early": fno_error_table(data, linear, "[0, T]", early),
        "late": fno_error_table(data, linear, "(T, 2T]", late),
        "seeds": fno_seeds_table(runs, data),
    }
    for name, content in blocks.items():
        text = replace_block(text, name, content)
    return text


def load_costs():
    """One results file per machine."""
    paths = sorted((REPO / "results/cost_linear").glob("*.json"))
    return [read_results(path) for path in paths]


def _median(timing):
    return timing["median"]


def cost_summary(data):
    """Costs of the chosen models on one machine, in seconds, with the derived numbers."""
    rank = data["chosen"]["pod_galerkin"]["rank"]
    galerkin = data["pod_galerkin"]
    model = next(entry for entry in galerkin["by_rank"] if entry["rank"] == rank)
    full, online = _median(data["full"]["online"]), _median(model["online"])
    training = data["training_runs"]
    # A run has equal steps, so its time is proportional to its end time.
    generation = training["count"] * full * training["end_time"] / (2 * T)
    offline = generation + _median(galerkin["svd"]) + _median(model["assembly"])
    return {
        "full": full, "online": online, "speedup": full / online, "generation": generation,
        "svd": _median(galerkin["svd"]), "assembly": _median(model["assembly"]),
        # Runs after which the reduced model has paid for its offline cost.
        "break_even": math.ceil(offline / (full - online)) if online < full else None,
        "fno": _median(data["fno"]["online"]),
        "dmd_fit": _median(data["dmd"]["fit"]), "dmd_online": _median(data["dmd"]["online"]),
    }  # fmt: skip


def cost_machine_tables(costs):
    online = [
        "| Machine | Reference solver (s) | POD-Galerkin (s) | Speedup | FNO (s) | Speedup "
        "| DMD forecast (s) |",
        "|---" * 7 + "|",
    ]
    offline = [
        "| Machine | Training runs (s) | SVD (s) | Assembly (s) | Runs to break even | DMD fit (s) |",
        "|---" * 6 + "|",
    ]
    for i, cost in enumerate(costs, start=1):
        c = cost_summary(cost["data"])
        online.append(
            f"| {i}: {cost['provenance']['hardware']['cpu']} | {c['full']:.3f} | {c['online']:.3f} "
            f"| {c['speedup']:.1f} | {c['fno']:.3f} | {c['full'] / c['fno']:.1f} | {c['dmd_online']:.1e} |"
        )
        offline.append(
            f"| {i} | {c['generation']:.0f} | {c['svd']:.1f} | {c['assembly']:.3f} "
            f"| {c['break_even'] or 'never'} | {c['dmd_fit']:.1e} |"
        )
    return "\n".join(online), "\n".join(offline)


def _speedup(value):
    return f"{value:.0f}" if value >= 10 else f"{value:.1f}"


def cost_rank_table(costs):
    """Ranges over machines of the median times."""
    rows = [
        "| Rank | Stored model (MB) | Time per run (s) | Speedup over the full solver |",
        "|---" * 4 + "|",
    ]
    fulls = [_median(cost["data"]["full"]["online"]) for cost in costs]
    for entries in zip(*(cost["data"]["pod_galerkin"]["by_rank"] for cost in costs), strict=True):
        times = [_median(entry["online"]) for entry in entries]
        speedups = [full / time for full, time in zip(fulls, times)]
        rows.append(
            f"| {entries[0]['rank']} | {entries[0]['bytes'] / 1e6:.2f} "
            f"| {min(times):.4f} to {max(times):.4f} "
            f"| {_speedup(min(speedups))} to {_speedup(max(speedups))} |"
        )
    return "\n".join(rows)


def cost_page(text):
    """The page docs/cost.md with its tables filled in."""
    costs = load_costs()
    online, offline = cost_machine_tables(costs)
    text = replace_block(text, "online", online)
    text = replace_block(text, "offline", offline)
    return replace_block(text, "ranks", cost_rank_table(costs))


def _score_of(record):
    return min(t["score"] for t in record["trials"] if t["score"] is not None)


def _describe(config):
    steps = config["steps_per_save"]
    return f"{config['points']} points, {steps} step{'s' if steps > 1 else ''} per saved time"


def _coarse_seconds(cost, config):
    entries = cost["data"]["coarse"]
    return next(
        _median(e["online"]) for e in entries
        if (e["points"], e["steps_per_save"]) == (config["points"], config["steps_per_save"])
    )  # fmt: skip


def _range(values, form):
    return f"{min(values):{form}} to {max(values):{form}}"


def coarse_match_table(entries, scores, costs):
    """The matched baseline of each surrogate and what it costs."""
    rows = [
        "| Surrogate | Its score | Matched coarse solver | Its score | Surrogate (ms) "
        "| Coarse solver (ms) | Coarse solver faster by |",
        "|---" * 7 + "|",
    ]
    for method, value in scores.items():
        match = cheapest(entries, value)
        seconds = [_coarse_seconds(cost, match["config"]) for cost in costs]
        key = {"POD-Galerkin": "online", "FNO": "fno"}[method]
        own = [cost_summary(cost["data"])[key] for cost in costs]
        online = _range([1e3 * t for t in own], ".0f")
        factor = _range([a / b for a, b in zip(own, seconds)], ".0f") + " times"
        rows.append(
            f"| {method} | {value:.1e} | {_describe(match['config'])} | {match['score']:.1e} "
            f"| {online} | {_range([1e3 * t for t in seconds], '.1f')} | {factor} |"
        )
    return "\n".join(rows)


CASES = [(split, window) for split in SPLITS for window in ("[0, T]", "(T, 2T]")]


def dominating(entries, reference):
    """Least work with lower median and maximum test errors in every case.

    This looks at test errors, so it describes the results and selects nothing.
    """
    def better(entry):
        return all(
            entry["splits"][s]["relative_l2"][w][key] < reference[s]["windows"]["relative_l2"][w][key]
            for s, w in CASES for key in ("median", "max")
        )  # fmt: skip

    return min(filter(better, entries), key=lambda e: work(e["config"]))


def coarse_error_table(rows):
    lines = [
        "| Method | " + " | ".join(f"{SPLITS[s]}, {w}" for s, w in CASES) + " |",
        "|---" * (len(CASES) + 1) + "|",
    ]
    return "\n".join([*lines, *(f"| {name} | " + " | ".join(c) + " |" for name, c in rows)])


def coarse_page(text):
    """The page docs/coarse_solver.md with its tables filled in."""
    def data(name):
        return read_results(REPO / f"results/{name}.json")["data"]

    entries, linear, fno = (data(n) for n in ("coarse_solver", "evaluation_linear", "evaluation_fno"))
    entries, costs = entries["entries"], load_costs()
    scores = {
        "POD-Galerkin": _score_of(data("tuning_linear")["pod_galerkin"]),
        "FNO": _score_of(data("tuning_fno")["fno"]),
    }
    galerkin = {split: linear["splits"][split]["pod_galerkin"] for split in SPLITS}
    match = cheapest(entries, scores["POD-Galerkin"])
    strict = dominating(entries, galerkin)
    rows = [
        ("POD-Galerkin", [_cell(galerkin[s]["windows"]["relative_l2"][w]) for s, w in CASES]),
        ("FNO", [
            _seeds_cell([m["windows"]["relative_l2"][w] for m in fno["splits"][s]["fno"]])
            for s, w in CASES
        ]),
        *(
            (_describe(e["config"]), [_cell(e["splits"][s]["relative_l2"][w]) for s, w in CASES])
            for e in (match, strict)
        ),
    ]  # fmt: skip
    own = [cost_summary(cost["data"])["online"] for cost in costs]
    seconds = [_coarse_seconds(cost, strict["config"]) for cost in costs]
    factor = _range([a / b for a, b in zip(own, seconds)], ".0f")
    note = (
        f"The least work that gives lower median and maximum errors than POD-Galerkin in all "
        f"four columns is {_describe(strict['config'])}. It is {factor} times faster than "
        f"POD-Galerkin."
    )
    text = replace_block(text, "match", coarse_match_table(entries, scores, costs))
    text = replace_block(text, "errors", coarse_error_table(rows))
    return replace_block(text, "strict", note)


def operation_rows(costs, tuning_fno, grids):
    """Label, stored numbers, operations and seconds per machine of every method."""
    data = costs[0]["data"]
    rank, galerkin = data["chosen"]["pod_galerkin"]["rank"], data["pod_galerkin"]
    stored = next(e["bytes"] for e in galerkin["by_rank"] if e["rank"] == rank) // 8
    c = data["chosen"]["fno"]
    parameters = next(t["parameters"] for t in tuning_fno["training"] if t["config"] == c)
    saves = round(2 * T / SAVE_EVERY)
    summaries = [cost_summary(cost["data"]) for cost in costs]

    def seconds(key):
        return [s[key] for s in summaries]

    def coarse(points):
        config = {"points": points, "steps_per_save": 1}
        count = operations.full_solver(points, 1, saves, STORED_POINTS)
        return _describe(config), 0, count, [_coarse_seconds(cost, config) for cost in costs]

    return [
        (f"Reference solver, {POINTS} points", 0,
         operations.full_solver(POINTS, round(SAVE_EVERY / DT), saves, POINTS), seconds("full")),
        *(coarse(points) for points in grids),
        (f"POD-Galerkin, rank {rank}", stored,
         operations.pod_galerkin(rank, round(SAVE_EVERY / galerkin["dt"]), saves, STORED_POINTS),
         seconds("online")),
        ("FNO", parameters,
         operations.fno(c["width"], c["modes"], c["layers"], FNO_POINTS, saves, STORED_POINTS),
         seconds("fno")),
        (f"DMD forecast, rank {data['chosen']['dmd']['rank']}", data["dmd"]["bytes"] // 8,
         operations.dmd_forecast(data["chosen"]["dmd"]["rank"], saves // 2, STORED_POINTS),
         seconds("dmd_online")),
    ]  # fmt: skip


def operations_table(rows):
    lines = [
        "| Method | Stored numbers | Operations (millions) | Relative to the reference "
        "| Time (ms) | Operations per second (billions) |",
        "|---" * 6 + "|",
    ]
    reference = rows[0][2]
    for label, stored, count, seconds in rows:
        lines.append(
            f"| {label} | {stored} | {count / 1e6:.0f} | {count / reference:.2g} "
            f"| {_range([1e3 * t for t in seconds], '.3g')} "
            f"| {_range([count / t / 1e9 for t in seconds], '.1f')} |"
        )
    return "\n".join(lines)


def operations_page(text):
    """The page docs/operations.md with its table filled in."""
    tuning = read_results(REPO / "results/tuning_fno.json")["data"]["fno"]
    rows = operation_rows(load_costs(), tuning, (96, 192))
    return replace_block(text, "operations", operations_table(rows))


def training_size_table(data):
    """Median and maximum over validation runs, one value per draw of the training runs."""

    def cell(summaries, key):
        values = ["infinite" if s[key] is None else f"{s[key]:.1e}" for s in summaries]
        return ", ".join(values)

    methods = {"POD-Galerkin": "pod_galerkin", "Projection (best possible)": "projection"}
    rows = ["| Training runs | Method | Median | Maximum |", "|---|---|---|---|"]
    for size, errors in sorted(data["errors"].items(), key=lambda item: int(item[0])):
        summaries = {label: [e[key] for e in errors["linear"]] for label, key in methods.items()}
        summaries["FNO"] = errors["fno"]
        rows += [
            f"| {size} | {label} | {cell(s, 'median')} | {cell(s, 'max')} |"
            for label, s in summaries.items()
        ]
    return "\n".join(rows)


def training_loss_table(data, full):
    """Loss of the FNO after its last epoch, on the pairs it was trained on."""
    trainings = {int(size): runs for size, runs in data["trainings"].items()}
    full = [run for run in full if run["seed"] in data["draws"]]
    trainings[SPLIT_SETTINGS["train"]["count"]] = full
    rows = ["| Training runs | Epochs | Loss after the last epoch |", "|---|---|---|"]
    for size, runs in sorted(trainings.items()):
        losses = ", ".join(f"{run['loss_per_epoch'][-1]:.1e}" for run in runs)
        rows.append(f"| {size} | {runs[0]['config']['epochs']} | {losses} |")
    return "\n".join(rows)


def training_size_page(text):
    """The page docs/training_size.md with its tables filled in."""
    data = read_results(REPO / "results/training_size.json")["data"]
    full = read_results(REPO / "results/training_fno.json")["data"]["runs"]
    text = replace_block(text, "errors", training_size_table(data))
    return replace_block(text, "loss", training_loss_table(data, full))
