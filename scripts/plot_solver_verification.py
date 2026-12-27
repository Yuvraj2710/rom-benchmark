"""Plot results/solver_verification.json."""

import numpy as np

from rom_benchmark.plotting import FIGURES, MUTED, line, new_figure, save
from rom_benchmark.results import REPO, read_results


def plot(study, path):
    figure, (space, time) = new_figure(2)
    for i, case in enumerate(study.values()):
        line(space, case["space"]["points"], case["space"]["errors"], i, case["label"])
        steps, errors = np.array(case["time"]["dt"]), case["time"]["errors"]
        line(time, steps, errors, i, case["label"])
        time.plot(steps, errors[0] * (steps / steps[0]) ** 4, "--", color=MUTED, linewidth=1)
        measured = case["time"]["orders"]
        time.annotate(
            f"measured order\n{min(measured):.2f} to {max(measured):.2f}",
            (steps[0], errors[0]), xytext=(0, 10), textcoords="offset points",
            ha="center", fontsize=9,
        )  # fmt: skip
    space.set(yscale="log", xlabel="grid points N", ylabel="maximum error")
    space.set_xscale("log", base=2)
    sizes = sorted({n for case in study.values() for n in case["space"]["points"]})
    space.set_xticks(sizes, [str(n) for n in sizes])
    space.set_title("Refinement in space", loc="left", fontsize=11)
    time.set(xscale="log", yscale="log", xlabel="time step dt")
    time.set_title("Refinement in time (dashed: order 4)", loc="left", fontsize=11)
    time.margins(x=0.15, y=0.18)
    figure.legend(*space.get_legend_handles_labels(), frameon=False, ncols=2, loc="outside upper left")
    save(figure, path)


def main(folder):
    data = read_results(REPO / "results/solver_verification.json")["data"]
    plot(data, folder / "solver_verification.png")


if __name__ == "__main__":
    main(FIGURES)
