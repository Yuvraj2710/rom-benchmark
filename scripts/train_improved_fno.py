"""Train the FNO chosen by the search with five new seeds. Takes hours, even on a GPU.

A stopped run continues after the last finished training.
"""

from rom_benchmark.benchmark import SEED
from rom_benchmark.datasets import load_split
from rom_benchmark.improved_fno import chosen, train_all
from rom_benchmark.results import REPO, read_results, write_results

if __name__ == "__main__":
    config = chosen(read_results(REPO / "results/search_fno.json")["data"])
    runs = train_all(config, *load_split("train"))
    write_results(REPO / "results/training_improved_fno.json", {"runs": runs}, seed=SEED)
