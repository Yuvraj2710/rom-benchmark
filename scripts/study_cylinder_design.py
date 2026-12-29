"""Choose run length, grid and time step of the cylinder datasets by fixed rules."""

from rom_benchmark.cylinder_design import SEED, design_study
from rom_benchmark.results import REPO, write_results

if __name__ == "__main__":
    write_results(REPO / "results/cylinder_design.json", design_study(), seed=SEED)
