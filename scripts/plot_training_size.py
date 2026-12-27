"""Plot results/training_size.json."""

import numpy as np

from rom_benchmark.plotting import FIGURES, MARKERS, SERIES, line, new_figure, save, share_y
from rom_benchmark.results import REPO, read_results

PANELS = {"median": "Median over validation runs", "max": "Worst validation run"}


def main(folder):
    errors = read_results(REPO / "results/training_size.json")["data"]["errors"]
    sizes = sorted(int(size) for size in errors)
    methods = {
        "POD-Galerkin": (0, lambda e: [draw["pod_galerkin"] for draw in e["linear"]]),
        "FNO": (2, lambda e: e["fno"]),
    }
    figure, axes = new_figure(2)
    for ax, (key, title) in zip(axes, PANELS.items()):
        for name, (index, pick) in methods.items():
            draws = [[s[key] for s in pick(errors[str(size)])] for size in sizes]
            for size, values in zip(sizes, draws):
                ax.plot([size] * len(values), values, MARKERS[index], color=SERIES[index],
                        markersize=5, alpha=0.5, markeredgewidth=0)  # fmt: skip
            line(ax, sizes, [np.mean(values) for values in draws], index, f"{name}, mean over draws")
        ax.set(xscale="log", yscale="log", xlabel="training runs")
        ax.minorticks_off()
        ax.set_xticks(sizes, [str(size) for size in sizes])
        ax.set_title(title, loc="left", fontsize=11)
    axes[0].set_ylabel("relative L2 error on [0, T]")
    share_y(axes)
    figure.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncols=2, fontsize=9,
                  loc="outside upper left")  # fmt: skip
    save(figure, folder / "training_size.png")


if __name__ == "__main__":
    main(FIGURES)
