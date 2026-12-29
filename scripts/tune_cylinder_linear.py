"""Tune POD-Galerkin and DMD for the cylinder flow on validation data."""

from rom_benchmark.benchmark import SEED
from rom_benchmark.cylinder_linear import tuning
from rom_benchmark.results import REPO, write_results

if __name__ == "__main__":
    write_results(REPO / "results/cylinder_tuning_linear.json", tuning(), seed=SEED)
