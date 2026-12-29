"""Test the trained FNO on the cylinder flow. Refuses to replace results."""

from rom_benchmark.benchmark import SEED
from rom_benchmark.cylinder_fno_search import final_test
from rom_benchmark.results import REPO, read_results, write_results

if __name__ == "__main__":
    path = REPO / "results/cylinder_evaluation_fno.json"
    if path.exists():
        raise SystemExit(f"{path} exists, and the test splits are used only once")
    runs = read_results(REPO / "results/cylinder_training_fno.json")["data"]["runs"]
    write_results(path, final_test(runs), seed=SEED)
