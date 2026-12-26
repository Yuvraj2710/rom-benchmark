"""Train the chosen FNO with every seed. Takes hours, even on a GPU."""

from rom_benchmark.benchmark import SEED
from rom_benchmark.datasets import load_split
from rom_benchmark.fno_evaluation import train_seeds
from rom_benchmark.results import REPO, read_results, write_results
from rom_benchmark.training import Config

if __name__ == "__main__":
    chosen = read_results(REPO / "results/tuning_fno.json")["data"]["fno"]["chosen"]
    runs = train_seeds(Config(**chosen), *load_split("train"))
    write_results(REPO / "results/training_fno.json", {"runs": runs}, seed=SEED)
