import numpy as np
import pytest

from rom_benchmark import cylinder_comparison
from rom_benchmark.cylinder_comparison import (
    _two_digits, change_of_reynolds, load_costs, matched, ranks, run_errors, scores, summary,
)  # fmt: skip
from rom_benchmark.cylinder_data import T
from rom_benchmark.cylinder_tables import _data


def entry(rings, score):
    return {"config": {"rings": rings, "angles": 64, "steps_per_save": 20}, "score": score}


def test_the_match_has_the_least_work_among_the_good_enough(monkeypatch):
    entries = [entry(40, None), entry(57, 0.3), entry(80, 0.1), entry(113, 0.05), entry(160, 0.01)]
    monkeypatch.setattr(cylinder_comparison, "coarse_entries", lambda: entries)
    assert matched(0.1) is entries[2]
    assert matched(0.09) is entries[3]


def test_the_scores_are_those_of_the_chosen_models():
    galerkin = _data("cylinder_tuning_linear")["pod_galerkin"]
    chosen = next(t for t in galerkin["trials"] if t["config"] == galerkin["chosen"])
    assert scores()["POD-Galerkin"] == chosen["score"]


def machine(online):
    """One machine on which the reference takes 100 s and the matched solver 50 s."""
    def timed(seconds):
        return {"online": {"median": seconds}}

    chosen = _data("cylinder_tuning_linear")["pod_galerkin"]["chosen"]["rank"]
    return {
        "reference": timed(100.0), "fno": timed(3.0), "dmd": timed(1.0),
        "solvers": [{"config": matched(scores()["POD-Galerkin"])["config"], **timed(50.0)}],
        "pod_galerkin": [{"rank": chosen, "assembly": {"median": 10.0}, **timed(online)}],
        "training_runs": {"count": 4, "end_time": T, "before": T / 2},
    }  # fmt: skip


def test_offline_cost_and_break_even():
    found = summary(machine(10.0))
    # Four runs over 1.5 T of a reference that takes 100 s for 2T.
    assert found["training"] == pytest.approx(300.0)
    assert found["break_even"] == {"reference": 4, "solver": 8}
    assert summary(machine(60.0))["break_even"] == {"reference": 8, "solver": None}


def test_every_machine_timed_the_same_models():
    costs = [cost["data"] for cost in load_costs()]
    assert len(costs) == 5
    for cost in costs:
        assert [e["config"] for e in cost["solvers"]] == [e["config"] for e in costs[0]["solvers"]]
        assert cost["fno"]["config"] == _data("cylinder_search_fno")["chosen"]
        assert cost["dmd"]["config"] == _data("cylinder_tuning_linear")["dmd"]["chosen"]


def test_errors_and_changes_of_single_runs():
    # Both test splits share their start fields, so only the runs differ.
    inside, outside = (change_of_reynolds(s) for s in ("test_interpolation", "test_extrapolation"))
    assert inside.shape == outside.shape == (32,) and not np.allclose(inside, outside)
    for method in ("POD-Galerkin", "FNO", "DMD"):
        errors = run_errors("test_interpolation", method)
        assert errors.shape == (32,) and np.all(errors > 0)


def test_small_helpers():
    assert ranks([3.0, 1.0, 2.0]).tolist() == [2, 0, 1]
    assert [_two_digits(v) for v in (122.0, 0.0283, 6.34)] == ["120", "0.028", "6.3"]
