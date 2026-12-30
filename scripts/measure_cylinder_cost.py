"""Time every method on the cylinder flow, on a quiet machine."""

import os

# Must be set before NumPy loads its linear algebra library.
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

from rom_benchmark.benchmark import SEED  # noqa: E402
from rom_benchmark.cylinder_cost import cost_study  # noqa: E402
from rom_benchmark.cylinder_tables import coarse_entries, front  # noqa: E402
from rom_benchmark.results import REPO, read_results, write_results  # noqa: E402


def chosen(name, method=None):
    data = read_results(REPO / f"results/{name}.json")["data"]
    return (data[method] if method else data)["chosen"]


if __name__ == "__main__":
    solvers = [entry["config"] for entry in front(coarse_entries())]
    result = cost_study(
        solvers, chosen("cylinder_search_fno"), chosen("cylinder_tuning_linear", "dmd")
    )
    write_results(REPO / "results/cost_cylinder.json", result, seed=SEED)
