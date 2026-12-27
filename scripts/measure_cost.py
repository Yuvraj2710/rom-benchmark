"""Measure the cost of the full solver and the surrogates on a quiet machine."""

import os

# Must be set before NumPy loads its linear algebra library.
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

from rom_benchmark.benchmark import SEED  # noqa: E402
from rom_benchmark.cost import cost_study  # noqa: E402
from rom_benchmark.results import REPO, read_results, write_results  # noqa: E402

if __name__ == "__main__":
    chosen = read_results(REPO / "results/evaluation_linear.json")["data"]["chosen"]
    tuned = read_results(REPO / "results/tuning_fno.json")["data"]["fno"]
    chosen["fno"] = tuned["chosen"]
    write_results(REPO / "results/cost_linear.json", cost_study(chosen), seed=SEED)
