"""Compare more rings for the cylinder datasets, since none of the first study was enough."""

from rom_benchmark.cylinder_design import SEED, more_rings_study
from rom_benchmark.results import REPO, read_results, write_results

if __name__ == "__main__":
    horizon = read_results(REPO / "results/cylinder_design.json")["data"]["chosen"]["T"]
    write_results(REPO / "results/cylinder_design_rings.json", more_rings_study(horizon), seed=SEED)
