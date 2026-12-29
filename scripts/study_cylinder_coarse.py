"""Measure the errors of the cylinder solver on coarser grids and with larger steps."""

from rom_benchmark.benchmark import SEED
from rom_benchmark.cylinder_coarse import coarse_study
from rom_benchmark.results import REPO, write_results

if __name__ == "__main__":
    write_results(REPO / "results/cylinder_coarse.json", coarse_study(), seed=SEED)
