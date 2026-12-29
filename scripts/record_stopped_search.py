"""Collect the records of the FNO search that was stopped (docs/cylinder_fno.md)."""

from rom_benchmark.benchmark import SEED
from rom_benchmark.cylinder_fno_search import FOLDER, STOPPED
from rom_benchmark.results import read_results, write_results

if __name__ == "__main__":
    paths = sorted((FOLDER / "search_stopped").glob("trial_*/record.json"))
    write_results(STOPPED, {"trials": [read_results(path)["data"] for path in paths]}, seed=SEED)
