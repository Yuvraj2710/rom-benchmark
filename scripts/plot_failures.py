"""Plot the worst runs and the measurements that explain them."""

import numpy as np

from rom_benchmark.burgers import grid
from rom_benchmark.failure_tables import EARLY, LATE, METHODS, errors_of, load_study
from rom_benchmark.plotting import INK, MUTED, SERIES, new_figure, save
from rom_benchmark.results import REPO
from rom_benchmark.tables import SPLITS


def plot_worst(study, path):
    worst = study["splits"]["test_extrapolation"]["worst"]
    nu = study["splits"]["test_extrapolation"]["nu"]
    figure, axes = new_figure(4, width=13, height=3.4)
    for ax, (method, label) in zip(axes, METHODS.items()):
        case = worst[method]
        x = grid(len(case["true"]))
        ax.plot(x, case["true"], color=INK, linewidth=2.5, label="reference")
        ax.plot(x, case["predicted"], color=SERIES[1], linewidth=1.5, label="prediction")
        ax.set_title(
            f"{label}, error {case['error']:.2g}\n"
            f"run {case['run']}, viscosity {nu[case['run']]:.3f}, t = {case['time']:.2f}",
            loc="left", fontsize=9.5,
        )  # fmt: skip
        ax.set(xlabel="x", xlim=(0, 2 * np.pi))
    axes[0].set_ylabel("u")
    axes[0].legend(frameon=False, fontsize=9)
    save(figure, path)


def plot_causes(study, path):
    figure, axes = new_figure(3, width=12, height=4)
    colors = dict(zip(SPLITS, SERIES))
    for split, label in SPLITS.items():
        data = study["splits"][split]
        style = {"color": colors[split], "s": 22, "marker": "os"[list(SPLITS).index(split)],
                 "edgecolors": "white", "linewidths": 0.5, "label": f"{label} in viscosity"}  # fmt: skip
        axes[0].scatter(data["projection"][LATE], errors_of(data, "pod_galerkin", LATE), **style)
        axes[1].scatter(data["dmd_subspace"], errors_of(data, "dmd", LATE), **style)
        axes[2].scatter(data["steepest"][EARLY], errors_of(data, "fno", EARLY), **style)
    for ax in axes:
        ax.set(xscale="log", yscale="log")
    for ax in axes[:2]:
        ends = [min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
        ax.plot(ends, ends, color=MUTED, linewidth=1, linestyle="--", zorder=0, label="equal")
        ax.set(xlim=ends, ylim=ends)
    axes[2].axvline(study["training_steepest"], color=MUTED, linewidth=1, linestyle=":",
                    label="steepest in training")  # fmt: skip
    axes[2].set_xticks([2, 5, 10, 20, 40], ["2", "5", "10", "20", "40"])
    axes[2].minorticks_off()
    titles = ("POD-Galerkin: limited by its basis", "DMD: limited by what it has seen",
              "FNO: steep fronts and low viscosity")  # fmt: skip
    labels = ("projection error on (T, 2T]", "projection error on the seen snapshots",
              "largest slope of the run on [0, T]")  # fmt: skip
    for ax, title, label in zip(axes, titles, labels):
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.set_xlabel(label)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    axes[0].set_ylabel("relative L2 error of each run")
    save(figure, path)


if __name__ == "__main__":
    study = load_study()
    plot_worst(study, REPO / "docs/figures/worst_cases.png")
    plot_causes(study, REPO / "docs/figures/failure_causes.png")
