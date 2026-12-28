"""Measure the FNO chosen by the search on the new test splits. Works only once."""

from rom_benchmark.improved_fno import measure_once
from rom_benchmark.results import REPO, read_results

if __name__ == "__main__":
    runs = read_results(REPO / "results/training_improved_fno.json")["data"]["runs"]
    measure_once(runs, REPO / "results/evaluation_improved_fno.json")
