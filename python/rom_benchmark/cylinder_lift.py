"""Why the FNO predicts too much lift at low Reynolds numbers, on validation runs."""

import numpy as np

from rom_benchmark.cylinder_data import STORED, load_split
from rom_benchmark.cylinder_evaluation import FLOW, LAST
from rom_benchmark.cylinder_fields import move, to_modes, wall_forces
from rom_benchmark.cylinder_fno import GRID, Config, coarsen
from rom_benchmark.cylinder_fno_search import FOLDER, load, predictor


def amplitude(signal):
    """Of a sine wave with this mean square."""
    return float(np.sqrt(2 * np.mean((signal - np.mean(signal)) ** 2)))


def parts(modes, reynolds):
    """Amplitudes of the lift on (T, 2T], and of its two parts."""
    pressure, friction = (part.real for part in wall_forces(modes[LAST + 1 :], reynolds, FLOW.spacing))
    return {
        "lift": amplitude(pressure + friction), "pressure": amplitude(pressure),
        "friction": amplitude(friction),
    }  # fmt: skip


def lift_study(runs, folder=FOLDER / "final", device=None):
    networks = [
        predictor(load(Config(**r["training"]["config"]), folder / f"seed_{r['training']['seed']}/weights.pt", device))
        for r in runs
    ]  # fmt: skip
    result = []
    for field, reynolds in zip(*load_split("validation")):
        result.append({
            "reynolds": float(reynolds), "true": parts(to_modes(field), reynolds),
            # The true fields, moved to the grid of the network and back.
            "grid": parts(to_modes(move(coarsen(field), GRID, STORED)), reynolds),
            "fno": [parts(predict(field[0], reynolds), reynolds) for predict in networks],
        })  # fmt: skip
    return {"seeds": [r["training"]["seed"] for r in runs], "runs": result}
