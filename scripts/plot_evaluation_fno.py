"""Plot results/evaluation_fno.json next to the linear methods."""

import numpy as np

from rom_benchmark.benchmark import T
from rom_benchmark.plotting import FIGURES, INK, MUTED, SERIES, new_figure, save, share_y
from rom_benchmark.results import REPO, read_results

PANELS = {
    "test_interpolation": "Interpolation in viscosity",
    "test_extrapolation": "Extrapolation in viscosity",
}


def median(measured):
    curve = measured["relative_l2_over_time"]["median"]
    return np.array([np.nan if value is None else value for value in curve])


def main(folder):
    fno = read_results(REPO / "results/evaluation_fno.json")["data"]
    linear = read_results(REPO / "results/evaluation_linear.json")["data"]
    times = np.array(fno["times"])
    late = times > T
    figure, axes = new_figure(2)
    for ax, (split, title) in zip(axes, PANELS.items()):
        seeds = np.array([median(m) for m in fno["splits"][split]["fno"]])
        ax.fill_between(times, seeds.min(axis=0), seeds.max(axis=0), color=SERIES[2], alpha=0.3,
                        linewidth=0, label="FNO, range over seeds")  # fmt: skip
        ax.plot(times, seeds.mean(axis=0), color=SERIES[2], linewidth=2, label="FNO, mean over seeds")
        methods = linear["splits"][split]
        ax.plot(times, median(methods["pod_galerkin"]), color=SERIES[0], linewidth=2, linestyle="--",
                label="POD-Galerkin")  # fmt: skip
        ax.plot(times[late], median(methods["dmd"])[late], "-.", color=SERIES[1], linewidth=2,
                label="DMD forecast")  # fmt: skip
        ax.plot(times[late], median(methods["persistence"])[late], ":", color=INK, linewidth=2,
                label="field at T held fixed")  # fmt: skip
        ax.axvline(T, color=MUTED, linestyle="--", linewidth=1)
        ax.set(yscale="log", xlabel="time", xlim=(0, times[-1]))
        ax.set_title(title, loc="left", fontsize=11)
    axes[0].set_ylabel("median relative L2 error")
    for ax in axes:
        ax.set_ylim(bottom=1e-6)
    share_y(axes)
    figure.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncols=5, fontsize=9,
                  loc="outside upper left")  # fmt: skip
    save(figure, folder / "fno_error_against_time.png")


if __name__ == "__main__":
    main(FIGURES)
