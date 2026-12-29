"""Search for an FNO for the cylinder flow. Takes hours, even on a GPU.

A stopped search continues after the last finished trial.
"""

from rom_benchmark.benchmark import SEED
from rom_benchmark.cylinder_fno_search import run_search
from rom_benchmark.results import REPO, write_results

if __name__ == "__main__":
    write_results(REPO / "results/cylinder_search_fno.json", run_search(), seed=SEED)
