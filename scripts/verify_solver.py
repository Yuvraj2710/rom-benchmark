"""Measure solver errors against exact solutions and save them."""

from rom_benchmark.results import REPO, write_results
from rom_benchmark.verification import convergence_study

if __name__ == "__main__":
    # Nothing here is random. The seed is recorded because every file has one.
    write_results(REPO / "results/solver_verification.json", convergence_study(), seed=0)
