"""Measure projection errors of POD and Fourier subspaces."""

from rom_benchmark.benchmark import SEED
from rom_benchmark.projection import projection_study
from rom_benchmark.results import REPO, write_results

if __name__ == "__main__":
    write_results(REPO / "results/projection_study.json", projection_study(), seed=SEED)
