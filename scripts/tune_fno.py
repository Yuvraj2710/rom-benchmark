"""Tune the FNO on the validation split. Takes hours, even on a GPU."""

from rom_benchmark.benchmark import SEED
from rom_benchmark.fno_tuning import tuning
from rom_benchmark.results import REPO, write_results

if __name__ == "__main__":
    write_results(REPO / "results/tuning_fno.json", tuning(), seed=SEED)
