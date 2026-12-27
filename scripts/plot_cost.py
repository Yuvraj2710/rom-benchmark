"""Plot the speedup of POD-Galerkin against its rank, one line per machine."""

from rom_benchmark.plotting import INK, MUTED, new_figure, line, save
from rom_benchmark.results import REPO
from rom_benchmark.tables import load_costs

if __name__ == "__main__":
    costs = load_costs()
    figure, ax = new_figure(1, width=6.5, height=4.2)
    # Machines of one maker behave alike, so the maker sets the color.
    makers = ["Intel", "AMD"]
    labelled = set()
    for cost in costs:
        data = cost["data"]
        maker = "AMD" if "AMD" in cost["provenance"]["hardware"]["cpu"].upper() else "Intel"
        full = data["full"]["online"]["median"]
        by_rank = data["pod_galerkin"]["by_rank"]
        line(ax, [e["rank"] for e in by_rank], [full / e["online"]["median"] for e in by_rank],
             makers.index(maker), None if maker in labelled else f"{maker} machines")  # fmt: skip
        labelled.add(maker)
    ax.axhline(1, color=INK, linewidth=1.2, linestyle="--", label="as fast as the full solver")
    rank = costs[0]["data"]["chosen"]["pod_galerkin"]["rank"]
    ax.axvline(rank, color=MUTED, linewidth=1.2, linestyle=":", label=f"chosen rank, {rank}")
    ax.set(yscale="log", xlabel="rank", ylabel="speedup over the full solver")
    ax.legend(frameon=False, loc="lower left")
    save(figure, REPO / "docs/figures/cost_against_rank.png")
