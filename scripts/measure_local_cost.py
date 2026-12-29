"""Time separate POD bases next to one basis and the coarse solvers, on a quiet machine."""

import os

# Must be set before NumPy loads its linear algebra library.
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

from rom_benchmark.benchmark import SEED  # noqa: E402
from rom_benchmark.cost import local_cost_study  # noqa: E402
from rom_benchmark.results import REPO, read_results, write_results  # noqa: E402

if __name__ == "__main__":
    chosen = read_results(REPO / "results/search_local_bases.json")["data"]["chosen"]
    write_results(REPO / "results/cost_local_bases.json", local_cost_study(chosen), seed=SEED)
