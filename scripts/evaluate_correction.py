"""Measure the learned correction on the new test splits. Works only once."""

from rom_benchmark.correction_final import evaluate_once
from rom_benchmark.results import REPO, read_results

if __name__ == "__main__":
    runs = read_results(REPO / "results/training_learned_correction.json")["data"]["runs"]
    evaluate_once(runs, REPO / "results/evaluation_learned_correction.json")
