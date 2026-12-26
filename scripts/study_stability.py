"""Study stability and damping of the reduced model at low viscosity."""

from rom_benchmark.design import SEED
from rom_benchmark.results import REPO, write_results
from rom_benchmark.stability import stability_study

if __name__ == "__main__":
    write_results(REPO / "results/stability_study.json", stability_study(), seed=SEED)
