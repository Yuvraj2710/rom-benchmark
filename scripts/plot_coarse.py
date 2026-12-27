"""Plot error against time per run for the coarse solver and POD-Galerkin."""

import numpy as np

from rom_benchmark.plotting import INK, line, new_figure, save, share_y
from rom_benchmark.results import REPO, read_results
from rom_benchmark.tables import SPLITS, load_costs

WINDOW = "[0, T]"


def across_machines(timings):
    """Median over machines of the median time, in milliseconds."""
    return 1e3 * float(np.median([t["online"]["median"] for t in timings]))


if __name__ == "__main__":
    costs = [cost["data"] for cost in load_costs()]
    coarse = read_results(REPO / "results/coarse_solver.json")["data"]["entries"]
    linear = read_results(REPO / "results/evaluation_linear.json")["data"]
    fno = read_results(REPO / "results/evaluation_fno.json")["data"]
    single = [i for i, e in enumerate(coarse) if e["config"]["steps_per_save"] == 1]
    ranks = linear["ranks"]["pod_galerkin"]
    figure, axes = new_figure(2, height=4.2)
    for ax, (split, title) in zip(axes, SPLITS.items()):
        x = [across_machines([c["coarse"][i] for c in costs]) for i in single]
        y = [coarse[i]["splits"][split]["relative_l2"][WINDOW]["median"] for i in single]
        line(ax, x, y, 2, "full solver, one step per saved time")
        for i, xi, yi in zip(single, x, y):
            points = coarse[i]["config"]["points"]
            # The points between these lie too close together to be labelled.
            if points in (64, 96, 128, 192, 1024):
                offset, side = ((7, 4), "left") if points == 1024 else ((-8, -3), "right")
                ax.annotate(f"{points} points", (xi, yi), xytext=offset, ha=side, fontsize=8,
                            textcoords="offset points",
                            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})  # fmt: skip
        by_rank = [{e["rank"]: e for e in c["pod_galerkin"]["by_rank"]} for c in costs]
        x = [across_machines([c[r] for c in by_rank]) for r in ranks]
        y = [e[WINDOW]["median"] for e in linear["splits"][split]["against_rank"]["pod_galerkin"]]
        line(ax, x, y, 0, "POD-Galerkin")
        for r, xi, yi in zip(ranks, x, y):
            ax.annotate(f"rank {r}", (xi, yi), xytext=(7, 4), textcoords="offset points", fontsize=8)
        seeds = [m["windows"]["relative_l2"][WINDOW]["median"] for m in fno["splits"][split]["fno"]]
        ax.axhline(np.mean(seeds), color=INK, linestyle=":", linewidth=1.5,
                   label="FNO error (time not measured)")  # fmt: skip
        ax.set(xscale="log", yscale="log", xlabel="time per run (ms)", xlim=(0.4, 200))
        ax.set_title(f"{title} in viscosity", loc="left", fontsize=11)
    axes[0].set_ylabel(f"median relative L2 error on {WINDOW}")
    share_y(axes)
    figure.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncols=3, loc="outside upper left")
    save(figure, REPO / "docs/figures/coarse_error_against_time.png")
