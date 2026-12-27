"""Measure the models of version 1.0.0 on the new test splits."""

from rom_benchmark.benchmark import SEED
from rom_benchmark.results import REPO, write_results
from rom_benchmark.retest import retest

if __name__ == "__main__":
    write_results(REPO / "results/retest.json", retest(), seed=SEED)
