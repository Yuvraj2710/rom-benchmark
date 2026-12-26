"""Tune POD-Galerkin and DMD on the validation split."""

from rom_benchmark.benchmark import SEED
from rom_benchmark.evaluation import tuning
from rom_benchmark.results import REPO, write_results

if __name__ == "__main__":
    write_results(REPO / "results/tuning_linear.json", tuning(), seed=SEED)
