"""Measure the cylinder models of version 1.2.0 on new test runs. Refuses to replace results."""

from rom_benchmark.benchmark import SEED
from rom_benchmark.cylinder_retest import RESULTS, retest
from rom_benchmark.results import write_results

if __name__ == "__main__":
    if RESULTS.exists():
        raise SystemExit(f"{RESULTS} exists, and the test splits are used only once")
    write_results(RESULTS, retest(), seed=SEED)
