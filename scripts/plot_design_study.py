"""Plot results/design_study.json."""

from rom_benchmark.plotting import FIGURES, MUTED, SERIES, line, new_figure, save
from rom_benchmark.results import REPO, read_results


def plot(study, path):
    figure, (space, time, energy) = new_figure(3, width=12.0)
    tolerance = study["rules"]["tolerance"]
    panels = (
        (space, "points", "grid points N", "Refinement in space"),
        (time, "dt", "time step dt", "Refinement in time"),
    )
    for ax, key, label, title in panels:
        data = study["resolution"]["space" if ax is space else "time"]
        line(ax, data[key], data["errors"], 0, None)
        ax.axhline(tolerance, color=MUTED, linestyle="--", linewidth=1)
        ax.annotate("tolerance", (0.02, tolerance), xycoords=("axes fraction", "data"),
                    xytext=(0, 4), textcoords="offset points", color=MUTED, fontsize=9)  # fmt: skip
        ax.set(xscale="log", yscale="log", xlabel=label)
        ax.minorticks_off()
        ax.set_xticks(data[key], [f"{v:g}" for v in data[key]])
        ax.set_title(title, loc="left", fontsize=11)
    space.set_ylabel("worst maximum error")

    horizon = study["horizon"]["T"]
    for i, history in enumerate(study["energy"]["histories"]):
        times = study["energy"]["times"]
        energy.fill_between(times, history["min"], history["max"], color=SERIES[i], alpha=0.15, linewidth=0)
        energy.plot(times, history["median"], color=SERIES[i], linewidth=2, linestyle=("-", "--")[i],
                    label=f"nu = {history['nu']:g}")  # fmt: skip
    energy.axvline(horizon, color=MUTED, linestyle="--", linewidth=1)
    energy.annotate("T", (horizon, 1.0), xytext=(4, 0), textcoords="offset points", color=MUTED)
    energy.set(xlabel="time", ylabel="energy / initial energy", ylim=(0, 1.05), xlim=(0, 2 * horizon))
    energy.set_xticks(range(int(2 * horizon) + 1))
    energy.set_title("Energy: median and range of fields", loc="left", fontsize=11)
    energy.legend(frameon=False)
    save(figure, path)


def main(folder):
    data = read_results(REPO / "results/design_study.json")["data"]
    plot(data, folder / "design_study.png")


if __name__ == "__main__":
    main(FIGURES)
