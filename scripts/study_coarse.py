"""Measure the errors of the full solver on coarser grids and with larger steps."""

from rom_benchmark.benchmark import SEED
from rom_benchmark.coarse import coarse_study
from rom_benchmark.results import REPO, write_results

if __name__ == "__main__":
    write_results(REPO / "results/coarse_solver.json", coarse_study(), seed=SEED)
