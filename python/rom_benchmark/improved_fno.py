"""The FNO chosen by the search against that of version 1.0.0 (docs/improved_fno.md)."""

from rom_benchmark.benchmark import SEED
from rom_benchmark.comparison import TASKS, linear_row, seed_spread, typical
from rom_benchmark.datasets import DATA
from rom_benchmark.results import REPO, provenance, read_results, write_results
from rom_benchmark.retest import NEW
from rom_benchmark.tables import COLUMNS, _seeds_cell, replace_block

# SEED was used for tuning and the five after it for the published networks.
SEEDS = tuple(range(SEED + 6, SEED + 11))
WEIGHTS = DATA / "fno_improved"


def chosen(search):
    """The configuration to train, if the search is complete and found another one."""
    if search["chosen"] is None:
        raise ValueError("the search is not finished")
    if search["chosen"] == search["published"]:
        raise ValueError("the published configuration won, so there is nothing to train")
    return search["chosen"]


def train_all(config, u, nu, seeds=SEEDS, folder=WEIGHTS, device=None):
    """One record per seed. Finished trainings are taken from an earlier start."""
    # PyTorch is optional for the tables, which also use this module.
    from rom_benchmark.fno_evaluation import train_seeds
    from rom_benchmark.training import Config

    runs = []
    for seed in seeds:
        path = folder / f"seed_{seed}.json"
        if path.exists():
            record = read_results(path)["data"]
            if record["config"] != config or record["seed"] != seed:
                raise ValueError(f"{path} belongs to another training")
        else:
            record = train_seeds(Config(**config), u, nu, [seed], folder, device)[0]
            # The trainings may be spread over several starts.
            record |= {"git": provenance(seed)["git"]}
            write_results(path, record, seed=seed)
        runs.append(record)
    return runs


def measure_once(runs, path, folder=WEIGHTS, device=None):
    """Errors on the new test splits, refused if they have been measured before."""
    from rom_benchmark.fno_evaluation import evaluate

    if path.exists():
        raise FileExistsError(f"{path} exists, and the new test splits are used only once")
    write_results(path, evaluate(runs, folder, device, tuple(NEW.values())), seed=SEED)


def rows(networks, window):
    """The errors of several seeds in the form that the comparison works with."""
    return {"runs": [linear_row(m, window)["runs"][0] for m in networks]}


def verdict(old, new, metric):
    """Whether the new model is better, worse or neither, by the rule for the seeds."""
    gap = typical(new, metric) - typical(old, metric)
    # Also neither if both are infinite, where the gap is not a number.
    if not abs(gap) > 2 * max(seed_spread(old, metric), seed_spread(new, metric)):
        return "no clear difference"
    return "better" if gap < 0 else "worse"


def compare(old, new):
    """Both models and the verdict for every task and error. Takes the splits of each."""
    table = {}
    for split, window in TASKS:
        before, after = (rows(splits[NEW[split]]["fno"], window) for splits in (old, new))
        table[split, window] = {m: (before, after, verdict(before, after, m)) for m in COLUMNS}
    return table


def _describe(config, published):
    """What a configuration changes, in words."""
    if config == published:
        return "Version 1.0.0"
    changes = ["mean conserved"]
    if config["saves_per_call"] > 1:
        changes.append(f"{config['saves_per_call']} saved times per call")
    if config["energy_weight"]:
        changes.append(f"energy weight {config['energy_weight']:g}")
    if config["calls_per_example"] > 1:
        changes.append(f"rollouts of {config['calls_per_example']} calls")
    return ", ".join(changes).capitalize()


def search_table(search):
    """Both scores and energy errors of every configuration, in the order of the search."""
    published = search["published"]
    # The first tuning scored the published configuration, but did not record its energy error.
    found = [(published, {"all": {"score": search["published_score"]}})]
    for trial in search["trials"]:
        match = [scores for config, scores in found if config == trial["config"]]
        if not match:
            match = [{}]
            found.append((trial["config"], match[0]))
        match[0][trial["data"]] = trial

    def cell(scores, data, key):
        if data not in scores or key not in scores[data]:
            return "not measured"
        value = scores[data][key]
        return "failed" if value is None else f"{value:.2e}"

    lines = [
        "| Configuration | Score, all viscosities | Energy error, all viscosities "
        "| Score, low viscosity | Energy error, low viscosity |",
        "|---" * 5 + "|",
    ]
    for config, scores in found:
        name = _describe(config, published)
        name = f"**{name}** (chosen)" if config == search["chosen"] else name
        cells = [cell(scores, d, key) for d in ("all", "low") for key in ("score", "energy")]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def final_table(table):
    lines = ["| Task | Error | Version 1.0.0 | Chosen FNO | Chosen FNO is |", "|---" * 5 + "|"]
    for key, task in TASKS.items():
        for metric, (*both, result) in table[key].items():
            cells = [_seeds_cell([run[metric] for run in row["runs"]]) for row in both]
            result = result if result.startswith("no") else f"**{result}**"
            lines.append(f"| {task} | {COLUMNS[metric]} | " + " | ".join([*cells, result]) + " |")
    return "\n".join(lines)


def improved_fno_page(text):
    """The page docs/improved_fno.md with its tables filled in."""
    def data(name):
        return read_results(REPO / f"results/{name}.json")["data"]

    runs, measured = data("training_improved_fno")["runs"], data("evaluation_improved_fno")
    if [run["sha256"] for run in runs] != measured["weights"]:
        raise ValueError("the evaluated weights are not those of the training record")
    text = replace_block(text, "search", search_table(data("search_fno")))
    table = compare(data("retest")["splits"], measured["splits"])
    return replace_block(text, "test", final_table(table))
