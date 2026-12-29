"""Measure how grid, time step and domain change the flow past a cylinder."""

from rom_benchmark.cylinder_verification import study
from rom_benchmark.results import REPO, write_results

if __name__ == "__main__":
    # Nothing here is random. The seed is recorded because every file has one.
    write_results(REPO / "results/cylinder_verification.json", study(), seed=0)
