"""Measure which test runs fail and test the explanations."""

from rom_benchmark.benchmark import SEED
from rom_benchmark.failures import failure_study
from rom_benchmark.results import REPO, write_results

if __name__ == "__main__":
    write_results(REPO / "results/failure_analysis.json", failure_study(), seed=SEED)
