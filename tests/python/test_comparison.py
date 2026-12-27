import numpy as np
import pytest

from rom_benchmark.comparison import SURROGATES, TASKS, collect, growth, leader, matrix, typical, worst
from rom_benchmark.results import REPO, read_results
from rom_benchmark.tables import COLUMNS


def row(*medians, largest=1.0):
    runs = [
        {m: {"median": x, "max": largest, "broken": 0} for m in COLUMNS} for x in medians
    ]  # fmt: skip
    return {"runs": runs, "growth": [2.0]}


def test_growth_compares_the_end_of_a_window_with_its_middle():
    curve = (np.arange(9) + 1.0).tolist()  # saved times 0 to 8, so T is time 4
    assert growth(curve, "[0, T]") == pytest.approx(5 / 3)
    assert growth(curve, "(T, 2T]") == pytest.approx(9 / 7)
    curve[8] = None
    assert growth(curve, "(T, 2T]") == float("inf")


def test_leader_needs_a_lead_beyond_the_seeds():
    seeds = row(0.9, 1.0, 1.1)  # standard deviation 0.1
    assert leader({"POD-Galerkin": row(0.7), "FNO": seeds}, "energy") == "POD-Galerkin"
    assert leader({"POD-Galerkin": row(0.85), "FNO": seeds}, "energy") is None
    assert leader({"POD-Galerkin": row(1.3), "FNO": seeds, "DMD": row(5.0)}, "energy") == "FNO"


def test_broken_runs_are_infinite():
    broken = row(0.1, None)
    broken["runs"][1]["energy"]["max"] = None
    assert typical(broken, "energy") == worst(broken, "energy") == float("inf")


def test_a_baseline_is_never_marked_as_best():
    rows = {"POD-Galerkin": row(0.2), "FNO": row(0.5, 0.5), "Coarse solver": row(0.1)}
    lines = matrix({key: rows for key in TASKS}).splitlines()[2:5]
    assert "**2.0e-01** / 1.0e+00" in lines[0]
    assert "**" not in lines[1] + lines[2]


def test_the_solver_with_192_points_beats_every_surrogate_as_the_page_says():
    entries = read_results(REPO / "results/coarse_solver.json")["data"]["entries"]
    config = {"points": 192, "steps_per_save": 1}
    errors = next(e["splits"] for e in entries if e["config"] == config)
    for (split, window), rows in collect()[0].items():
        surrogates = [rows[s] for s in SURROGATES if s in rows]
        for metric in COLUMNS:
            solver = errors[split][metric][window]
            assert solver["median"] < min(typical(row, metric) for row in surrogates)
            assert solver["max"] < min(worst(row, metric) for row in surrogates)
