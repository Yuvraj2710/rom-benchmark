"""Test the tuned POD-Galerkin and DMD on the cylinder flow. Refuses to replace results."""

from rom_benchmark.benchmark import SEED
from rom_benchmark.cylinder_linear import final_test
from rom_benchmark.results import REPO, read_results, write_results

if __name__ == "__main__":
    path = REPO / "results/cylinder_evaluation_linear.json"
    if path.exists():
        raise SystemExit(f"{path} exists, and the test splits are used only once")
    tuned = read_results(REPO / "results/cylinder_tuning_linear.json")["data"]
    chosen = {method: tuned[method]["chosen"] for method in ("pod_galerkin", "dmd")}
    write_results(path, final_test(chosen), seed=SEED)
