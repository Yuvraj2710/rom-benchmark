"""Measure the separate POD bases on the new test splits. Works only once."""

from rom_benchmark.benchmark import SEED
from rom_benchmark.local_bases import evaluate_once
from rom_benchmark.results import REPO, read_results

if __name__ == "__main__":
    chosen = read_results(REPO / "results/search_local_bases.json")["data"]["chosen"]
    evaluate_once(chosen, REPO / "results/evaluation_local_bases.json", SEED)
