import numpy as np
import pytest

from rom_benchmark import cylinder_coarse, cylinder_evaluation
from rom_benchmark.cylinder import Grid, disturbance, solve
from rom_benchmark.cylinder_coarse import MORE, configurations, predictor, work
from rom_benchmark.cylinder_data import SAVE_EVERY, STORED
from rom_benchmark.cylinder_fields import move, to_modes
from rom_benchmark.cylinder_tables import error_cell, front


def config(rings, angles, steps):
    return {"rings": rings, "angles": angles, "steps_per_save": steps}


def test_work_grows_with_every_setting():
    assert work(config(80, 64, 20)) == 2 * work(config(40, 64, 20)) == 2 * work(config(80, 64, 10))
    assert work(config(80, 128, 20)) > 2 * work(config(80, 64, 20))
    everything = configurations() + configurations(**MORE)
    assert len({tuple(c.values()) for c in everything}) == len(everything) == 81


@pytest.fixture(scope="module")
def start():
    grid = Grid(64, 57)
    return move(solve(grid, 100, 0.02, 20, 20, disturbance(grid)).last, grid, STORED)


def test_a_prediction_is_on_the_stored_grid_and_starts_at_the_given_field(start):
    predicted = predictor(config(80, 64, 20), saves=2)(start, 100.0)
    assert predicted.shape == (3, STORED.rings, STORED.angles // 2 + 1)
    assert np.max(np.abs(predicted[0] - to_modes(start))) < 1e-3 * np.max(np.abs(start))


def test_a_solution_that_blows_up_is_nan(start):
    # One step per saved time is far too large.
    assert np.all(np.isnan(predictor(config(57, 64, 1), saves=50)(start, 100.0)))


def test_the_score_ignores_everything_after_t(monkeypatch, start):
    grid = Grid(64, 57)
    fields = solve(grid, 100, 0.02, 10 * SAVE_EVERY, SAVE_EVERY, disturbance(grid), 1).fields
    fields = move(fields, grid, STORED)
    # The second half is garbage. LAST is the index of T.
    broken = np.concatenate([fields, np.full_like(fields[:10], np.nan)])
    monkeypatch.setattr(cylinder_evaluation, "load_split", lambda name: (broken[None], np.array([100.0])))
    monkeypatch.setattr(cylinder_evaluation, "LAST", 10)
    assert cylinder_evaluation.score(lambda field, reynolds: to_modes(fields)) == 0
    held = cylinder_evaluation.score(lambda field, reynolds: to_modes(np.repeat(fields[:1], 11, 0)))
    assert held > 0
    assert cylinder_evaluation.score(lambda field, reynolds: np.nan * to_modes(fields)) is None


def test_the_study_covers_all_configurations(monkeypatch):
    monkeypatch.setattr(cylinder_coarse, "score", lambda predict: None)
    entries = cylinder_coarse.coarse_study(configurations())["entries"]
    assert [e["config"] for e in entries] == configurations()
    assert all(e["splits"] == {} for e in entries)


def test_the_front_keeps_what_no_cheaper_setting_beats():
    entries = [{"score": s} for s in (None, 0.9, 1.0, 0.5, None, 0.5, 0.1)]
    assert [e["score"] for e in front(entries)] == [0.9, 0.5, 0.1]


def test_error_cells_show_broken_runs():
    assert error_cell({"median": 0.1, "max": 0.25, "broken": 0}) == "0.100 / 0.250"
    assert error_cell({"median": 0.1, "max": None, "broken": 2}) == "0.100 / infinite (2 broken)"
