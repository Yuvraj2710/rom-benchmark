"""Evaluate the trained FNOs on the test splits."""

from rom_benchmark.benchmark import SEED
from rom_benchmark.fno_evaluation import evaluate
from rom_benchmark.results import REPO, read_results, write_results

if __name__ == "__main__":
    runs = read_results(REPO / "results/training_fno.json")["data"]["runs"]
    write_results(REPO / "results/evaluation_fno.json", evaluate(runs), seed=SEED)
