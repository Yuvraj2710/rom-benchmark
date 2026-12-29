"""Search for a learned correction of the coarse solver on validation data.

Finished trials are read from their files, so a stopped search goes on.
"""

from concurrent.futures import ProcessPoolExecutor

from rom_benchmark.benchmark import SEED
from rom_benchmark.datasets import DATA
from rom_benchmark.learned_correction import search
from rom_benchmark.results import REPO, write_results

if __name__ == "__main__":
    folder = DATA / "correction_search"
    folder.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        result = search(folder, pool.map)
    write_results(REPO / "results/search_learned_correction.json", result, seed=SEED)
