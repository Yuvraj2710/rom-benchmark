"""Choose the time horizon, grid and time step by the rules in design.py."""

from rom_benchmark.design import SEED, design_study
from rom_benchmark.results import REPO, write_results

if __name__ == "__main__":
    write_results(REPO / "results/design_study.json", design_study(), seed=SEED)
