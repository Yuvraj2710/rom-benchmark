"""Plot results/evaluation_linear.json."""

import numpy as np

from rom_benchmark.benchmark import T
from rom_benchmark.plotting import FIGURES, INK, MUTED, SERIES, line, new_figure, save, share_y
from rom_benchmark.results import REPO, read_results

PANELS = {
    "test_interpolation": "Interpolation in viscosity",
    "test_extrapolation": "Extrapolation in viscosity",
}


def finish(figure, axes, path):
    figure.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncols=4, loc="outside upper left")
    save(figure, path)


def plot_ranks(data, path):
    figure, axes = new_figure(2)
    for ax, (split, title) in zip(axes, PANELS.items()):
        def median(method):
            return [e["(T, 2T]"]["median"] for e in data["splits"][split]["against_rank"][method]]

        line(ax, data["ranks"]["pod_galerkin"], median("pod_galerkin"), 0, "POD-Galerkin")
        ax.plot(data["ranks"]["projection"], median("projection"), "--", color=INK, linewidth=1.5,
                label="projection on the POD basis")  # fmt: skip
        line(ax, data["ranks"]["dmd"], median("dmd"), 1, "DMD")
        for method, label in (("pod_galerkin", None), ("dmd", "rank chosen on validation data")):
            rank = data["chosen"][method]["rank"]
            error = median(method)[data["ranks"][method].index(rank)]
            ax.plot(rank, error, "o", markersize=16, markerfacecolor="none", markeredgecolor=INK,
                    markeredgewidth=1.5, label=label)  # fmt: skip
        ax.set(yscale="log", xlabel="rank")
        ax.set_title(title, loc="left", fontsize=11)
    axes[0].set_ylabel("median relative L2 error on (T, 2T]")
    share_y(axes)
    finish(figure, axes, path)


def plot_times(data, path):
    figure, axes = new_figure(2)
    times = np.array(data["times"])
    late = times > T
    for ax, (split, title) in zip(axes, PANELS.items()):
        def median(method):
            curve = data["splits"][split][method]["relative_l2_over_time"]["median"]
            return np.array([np.nan if value is None else value for value in curve])

        ax.plot(times, median("pod_galerkin"), color=SERIES[0], linewidth=2, label="POD-Galerkin")
        ax.plot(times, median("projection"), "--", color=INK, linewidth=1.2, label="projection")
        ax.plot(times[late], median("dmd")[late], "-.", color=SERIES[1], linewidth=2, label="DMD forecast")
        ax.plot(times[late], median("persistence")[late], ":", color=MUTED, linewidth=2,
                label="field at T held fixed")  # fmt: skip
        ax.axvline(T, color=MUTED, linestyle="--", linewidth=1)
        ax.set(yscale="log", xlabel="time", xlim=(0, times[-1]))
        ax.set_title(title, loc="left", fontsize=11)
    axes[0].set_ylabel("median relative L2 error")
    for ax in axes:
        ax.set_ylim(bottom=1e-7)
    share_y(axes)
    finish(figure, axes, path)


def main(folder):
    data = read_results(REPO / "results/evaluation_linear.json")["data"]
    plot_ranks(data, folder / "linear_error_against_rank.png")
    plot_times(data, folder / "linear_error_against_time.png")


if __name__ == "__main__":
    main(FIGURES)
