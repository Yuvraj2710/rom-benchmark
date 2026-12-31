"""Plot error against time per run, and error against Reynolds number, for the cylinder flow."""

import math

import numpy as np

from rom_benchmark.cylinder_comparison import load_costs, scores
from rom_benchmark.cylinder_data import reynolds_numbers
from rom_benchmark.cylinder_design import TRAINED
from rom_benchmark.cylinder_evaluation import TEST_SPLITS
from rom_benchmark.cylinder_tables import _data, coarse_entries, front
from rom_benchmark.plotting import FIGURES, INK, MUTED, SERIES, line, new_figure, save


def across_machines(timings):
    """Median over machines of the median time, in seconds."""
    return float(np.median([t["online"]["median"] for t in timings]))


def accuracy_against_time(ax, costs):
    solvers = front(coarse_entries())
    x = [across_machines([c["solvers"][i] for c in costs]) for i in range(len(solvers))]
    order = np.argsort(x)
    line(ax, [x[i] for i in order], [solvers[i]["score"] for i in order], 2, "full solver")
    best = {}
    for trial in _data("cylinder_tuning_linear")["pod_galerkin"]["trials"]:
        rank = trial["config"]["rank"]
        best[rank] = min(trial["score"] or math.inf, best.get(rank, math.inf))
    ranks = [e["rank"] for e in costs[0]["pod_galerkin"]]
    x = [across_machines([c["pod_galerkin"][i] for c in costs]) for i in range(len(ranks))]
    y = [best[r] for r in ranks]
    line(ax, x, y, 0, "POD-Galerkin")
    for r, xi, yi in zip(ranks, x, y):
        if r == 60:
            continue  # too close to rank 40 for a second label
        place = {"xytext": (9, -3)} if r == ranks[0] else {"xytext": (0, -15), "ha": "center"}
        ax.annotate(f"rank {r}", (xi, yi), fontsize=8, textcoords="offset points", **place)
    line(ax, [across_machines([c["fno"] for c in costs])], [scores()["FNO"]], 1, "FNO")
    ax.set(xscale="log", yscale="log", xlabel="time per run (s)", ylabel="validation score")
    ax.set_title("Accuracy against cost", loc="left", fontsize=11)


def error_against_reynolds(ax):
    linear, fno = (_data(f"cylinder_evaluation_{name}")["splits"] for name in ("linear", "fno"))
    x = np.concatenate([reynolds_numbers(s) for s in TEST_SPLITS])
    errors = {
        "POD-Galerkin": [linear[s]["pod_galerkin"]["runs"]["late"] for s in TEST_SPLITS],
        "FNO": [np.mean([m["runs"]["late"] for m in fno[s]["seeds"]], axis=0) for s in TEST_SPLITS],
    }
    for index, (label, values) in enumerate(errors.items()):
        ax.scatter(x, np.concatenate(values), s=34, color=SERIES[index], marker="os"[index],
                   edgecolor="white", linewidth=0.8, label=label)  # fmt: skip
    ax.axhline(1, color=MUTED, linewidth=1, linestyle="--")
    ax.annotate("mean flow", (62, 1), xytext=(0, 4), textcoords="offset points", fontsize=8, color=INK)
    ax.axvline(TRAINED[1], color=MUTED, linewidth=1)
    ax.annotate("end of the training range", (TRAINED[1], 0.0036), xytext=(-5, 0), ha="right",
                textcoords="offset points", fontsize=8, color=INK)  # fmt: skip
    ax.set(yscale="log", xlabel="Reynolds number", ylabel="velocity error on (T, 2T]", ylim=(0.003, 3))
    ax.set_title("Test runs", loc="left", fontsize=11)


def main(folder):
    costs = [cost["data"] for cost in load_costs()]
    figure, axes = new_figure(2, height=4.2)
    accuracy_against_time(axes[0], costs)
    error_against_reynolds(axes[1])
    figure.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncols=3, loc="outside upper left")
    save(figure, folder / "cylinder_comparison.png")


if __name__ == "__main__":
    main(FIGURES)
