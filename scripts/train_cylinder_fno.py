"""Train the chosen FNO for the cylinder flow with five new seeds. Takes hours, even on a GPU."""

from rom_benchmark.benchmark import SEED
from rom_benchmark.cylinder_fno import Config
from rom_benchmark.cylinder_fno_search import train_final
from rom_benchmark.results import REPO, read_results, write_results

if __name__ == "__main__":
    chosen = read_results(REPO / "results/cylinder_search_fno.json")["data"]["chosen"]
    write_results(REPO / "results/cylinder_training_fno.json", train_final(Config(**chosen)), seed=SEED)
