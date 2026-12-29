"""Time the learned correction next to the plain coarse solvers, on a quiet machine."""

import os

# Must be set before NumPy loads its linear algebra library.
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

from rom_benchmark.benchmark import SEED  # noqa: E402
from rom_benchmark.cost import correction_cost_study  # noqa: E402
from rom_benchmark.results import REPO, read_results, write_results  # noqa: E402

if __name__ == "__main__":
    training = read_results(REPO / "results/training_learned_correction.json")["data"]
    result = correction_cost_study(training["timing"]["filters"])
    write_results(REPO / "results/cost_learned_correction.json", result, seed=SEED)
