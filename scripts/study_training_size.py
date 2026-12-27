"""Measure the error against the number of training runs. Takes hours, even on a GPU.

A stopped study continues after the last finished training.
"""

from rom_benchmark.benchmark import SEED
from rom_benchmark.results import REPO, read_results, write_results
from rom_benchmark.training_size import study

if __name__ == "__main__":
    linear, fno, full = (
        read_results(REPO / f"results/{name}.json")["data"]
        for name in ("tuning_linear", "tuning_fno", "training_fno")
    )
    chosen = {"pod_galerkin": linear["pod_galerkin"]["chosen"], "fno": fno["fno"]["chosen"]}
    write_results(REPO / "results/training_size.json", study(chosen, full["runs"]), seed=SEED)
