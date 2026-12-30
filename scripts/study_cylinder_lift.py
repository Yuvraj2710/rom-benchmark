"""Split the lift that the FNO predicts into pressure and friction, on validation runs."""

from rom_benchmark.benchmark import SEED
from rom_benchmark.cylinder_lift import lift_study
from rom_benchmark.results import REPO, read_results, write_results

if __name__ == "__main__":
    runs = read_results(REPO / "results/cylinder_training_fno.json")["data"]["runs"]
    write_results(REPO / "results/cylinder_fno_lift.json", lift_study(runs), seed=SEED)
