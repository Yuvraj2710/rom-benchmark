"""Train the correction chosen by the search with five new seeds.

A stopped run continues with the seeds that are not finished.
"""

from concurrent.futures import ProcessPoolExecutor

from rom_benchmark.benchmark import SEED
from rom_benchmark.correction_final import chosen, train_all
from rom_benchmark.results import REPO, read_results, write_results

if __name__ == "__main__":
    config = chosen(read_results(REPO / "results/search_learned_correction.json")["data"])
    with ProcessPoolExecutor(4) as pool:
        result = train_all(config, pool.map)
    write_results(REPO / "results/training_learned_correction.json", result, seed=SEED)
