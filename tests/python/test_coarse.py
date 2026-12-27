import numpy as np
import pytest

from rom_benchmark import coarse
from rom_benchmark.burgers import grid, solve
from rom_benchmark.coarse import cheapest, predict_coarse, resample, work


def field(points):
    return np.sin(grid(points)) + 0.4 * np.cos(9 * grid(points))


@pytest.mark.parametrize("points", [24, 96, 256])
def test_resample_keeps_the_field(points):
    assert np.allclose(resample(field(64), points), field(points), rtol=0, atol=1e-13)


def test_output_grid_only_changes_where_the_solution_is_read():
    native = solve(field(64), 0.1, 0.01, 2, 5)
    finer = solve(field(64), 0.1, 0.01, 2, 5, output_points=256)
    assert finer.shape == (6, 256)
    assert np.allclose(finer[:, ::4], native, rtol=0, atol=1e-13)


def test_coarse_prediction_keeps_the_runs_in_order_and_converges():
    initial = np.array([a * field(256) for a in (0.2, 0.4, 0.6)])
    nu = np.array([0.05, 0.1, 0.2])
    reference = np.array([solve(u, n, 0.001, 20, 10) for u, n in zip(initial, nu)])
    errors = [
        np.max(np.abs(predict_coarse(initial, nu, {"points": n, "steps_per_save": 4}, 10) - reference))
        for n in (32, 64, 128)
    ]
    assert errors[0] > 10 * errors[1] > 100 * errors[2]
    assert errors[2] < 1e-6


def test_a_diverged_run_is_broken_and_other_failures_are_raised(monkeypatch):
    def diverge(*_):
        raise RuntimeError("burgers_solve: Burgers solution is not finite; reduce dt")

    monkeypatch.setattr(coarse, "solve", diverge)
    config = {"points": 32, "steps_per_save": 1}
    assert np.all(np.isnan(predict_coarse(field(64)[None], np.array([0.1]), config, 2)))

    def fail(*_):
        raise RuntimeError("cannot read file")

    monkeypatch.setattr(coarse, "solve", fail)
    with pytest.raises(RuntimeError, match="cannot read"):
        predict_coarse(field(64)[None], np.array([0.1]), config, 2)


def test_cheapest_meets_the_target_with_least_work():
    def entry(points, steps, score):
        return {"config": {"points": points, "steps_per_save": steps}, "score": score}

    entries = [entry(64, 1, 0.5), entry(128, 1, 0.01), entry(256, 1, 0.001), entry(64, 1, None)]
    assert cheapest(entries, 0.02) == entries[1]
    assert cheapest(entries, 0.001) == entries[2]
    assert cheapest(entries, 1e-9) is None
    assert work(entries[0]["config"]) < work(entries[1]["config"])


def test_study_records_the_error_at_the_middle_and_end_of_both_windows(monkeypatch):
    times = np.arange(coarse.SAVES + 1)
    u = np.array([np.exp(-0.001 * times[:, None]) * a * field(64) for a in (1.0, 0.5)])
    # An error that grows in time by a known amount.
    monkeypatch.setattr(coarse, "load_split", lambda name: (u, np.array([0.1, 0.1])))
    monkeypatch.setattr(
        coarse, "predict_coarse",
        lambda initial, nu, config, saves=coarse.SAVES: u[:, : saves + 1]
        * (1 + 0.001 * times[: saves + 1, None]),
    )  # fmt: skip
    monkeypatch.setattr(coarse, "configurations", lambda: [{"points": 64, "steps_per_save": 1}])
    (entry,) = coarse.coarse_study()["entries"]
    for errors in entry["median_error_at"].values():
        assert np.allclose(errors, [0.05, 0.1, 0.15, 0.2])
