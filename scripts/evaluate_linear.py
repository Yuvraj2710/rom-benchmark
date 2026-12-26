"""Evaluate the tuned POD-Galerkin and DMD models on the test splits."""

from rom_benchmark.benchmark import SEED
from rom_benchmark.evaluation import evaluate
from rom_benchmark.results import REPO, read_results, write_results

if __name__ == "__main__":
    tuned = read_results(REPO / "results/tuning_linear.json")["data"]
    chosen = {name: record["chosen"] for name, record in tuned.items()}
    write_results(REPO / "results/evaluation_linear.json", evaluate(chosen), seed=SEED)
