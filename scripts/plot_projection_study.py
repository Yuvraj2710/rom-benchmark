"""Plot results/projection_study.json."""

from rom_benchmark.plotting import FIGURES, MARKERS, SERIES, new_figure, save, share_y
from rom_benchmark.results import REPO, read_results

PANELS = {
    "test_interpolation": "Interpolation in viscosity",
    "test_extrapolation": "Extrapolation in viscosity",
}
LABELS = {"pod": "POD", "fourier": "Fourier modes"}


def plot(study, path):
    figure, axes = new_figure(2)
    for ax, (split, title) in zip(axes, PANELS.items()):
        for i, (basis, label) in enumerate(LABELS.items()):
            for window, style in (("[0, T]", "-"), ("(T, 2T]", "--")):
                errors = [e[window]["median"] for e in study["errors"][split][basis]]
                ax.plot(study["ranks"], errors, style, color=SERIES[i], marker=MARKERS[i], linewidth=2,
                        markersize=7, markeredgecolor="white", label=f"{label}, {window}")  # fmt: skip
        ax.set(yscale="log", xlabel="rank")
        ax.set_title(title, loc="left", fontsize=11)
    axes[0].set_ylabel("projection error (median relative L2)")
    share_y(axes)
    figure.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncols=4, loc="outside upper left")
    save(figure, path)


def main(folder):
    data = read_results(REPO / "results/projection_study.json")["data"]
    plot(data, folder / "projection_study.png")


if __name__ == "__main__":
    main(FIGURES)
