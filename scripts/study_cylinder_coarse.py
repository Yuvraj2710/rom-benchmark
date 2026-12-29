"""Measure the errors of the cylinder solver on coarser grids and with larger steps.

With --finer, only the configurations that were added later are run.
"""

import argparse

from rom_benchmark.benchmark import SEED
from rom_benchmark.cylinder_coarse import MORE, coarse_study, configurations
from rom_benchmark.results import REPO, write_results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finer", action="store_true")
    finer = parser.parse_args().finer
    name, settings = ("cylinder_coarse_finer", MORE) if finer else ("cylinder_coarse", {})
    write_results(REPO / f"results/{name}.json", coarse_study(configurations(**settings)), seed=SEED)
