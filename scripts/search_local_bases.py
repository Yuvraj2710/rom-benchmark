"""Search for separate POD bases on validation data."""

from rom_benchmark.benchmark import SEED
from rom_benchmark.fno_search import load_data
from rom_benchmark.local_bases import search
from rom_benchmark.results import REPO, write_results

if __name__ == "__main__":
    write_results(REPO / "results/search_local_bases.json", search(load_data()), seed=SEED)
