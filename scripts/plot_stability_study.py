"""Plot results/stability_study.json."""

from rom_benchmark.plotting import FIGURES, line, new_figure, save, share_y
from rom_benchmark.results import REPO, read_results

WINDOW = "(T, 2T]"
SHOWN = [0.0, 0.01, 0.1]


def plot(study, path):
    viscosities = sorted({case["nu"] for case in study["cases"]})
    figure, axes = new_figure(len(viscosities))
    for ax, nu in zip(axes, viscosities):
        cases = [case for case in study["cases"] if case["nu"] == nu]
        ranks = [case["rank"] for case in cases]
        best = [case["projection"][WINDOW]["median"] for case in cases]
        ax.plot(ranks, best, "--", color="#191919", linewidth=1.5, label="projection (best possible)")
        for i, strength in enumerate(SHOWN):
            errors = [
                next(t for t in case["trials"] if t["strength"] == strength)["relative_l2"][WINDOW]["median"]
                for case in cases
            ]
            line(ax, ranks, errors, i, f"damping {strength:g}" if strength else "no damping")
        ax.set(yscale="log", xlabel="rank", xticks=ranks)
        ax.set_title(f"nu = {nu:g}", loc="left", fontsize=11)
    axes[0].set_ylabel(f"median relative L2 error on {WINDOW}")
    share_y(axes)
    figure.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncols=4, loc="outside upper left")
    save(figure, path)


def main(folder):
    data = read_results(REPO / "results/stability_study.json")["data"]
    plot(data, folder / "stability_study.png")


if __name__ == "__main__":
    main(FIGURES)
