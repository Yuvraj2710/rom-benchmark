import numpy as np
import pytest

from rom_benchmark.cylinder import Grid, disturbance, solve
from rom_benchmark.cylinder_data import SAVES as SAVES_2T
from rom_benchmark.cylinder_dmd import forecast
from rom_benchmark.cylinder_fields import Flow, to_modes
from rom_benchmark.cylinder_galerkin import (
    assemble, at_reynolds, eddy_damping, energy_coordinates, pod, project, quadrature, solve_reduced,
)  # fmt: skip
from rom_benchmark.cylinder_linear import dmd_predictor, held
from rom_benchmark.cylinder_metrics import run_errors, velocity_error
from rom_benchmark.cylinder_tables import ERRORS, error_row, tuning_table
from rom_benchmark.dmd import fit

GRID = Grid(64, 80, 20.0, 15.0)
SAVE, SAVES = 0.4, 100


@pytest.fixture(scope="module")
def flow():
    return Flow(GRID)


@pytest.fixture(scope="module")
def run():
    start = solve(GRID, 100, 0.01, 100, 100, disturbance(GRID)).last
    return to_modes(solve(GRID, 100, 0.01, SAVE * SAVES, SAVE, start, 1).fields)


@pytest.fixture(scope="module")
def basis(flow, run):
    return pod(flow, [run[:40], run[40:]], 20)


def test_the_basis_is_orthonormal_in_the_energy_of_the_velocity(flow, basis):
    axes = energy_coordinates(flow, basis.modes)
    assert np.max(np.abs(axes @ axes.T - np.eye(20))) < 1e-9
    assert np.linalg.norm(axes[0]) == pytest.approx(flow.norm(basis.modes[0]))


def test_the_missing_part_has_the_size_that_the_singular_values_give(flow, run, basis):
    left = flow.norm(run - basis.cut(6).expand(project(flow, basis.cut(6), run)))
    assert np.sum(left**2) == pytest.approx(np.sum(basis.values[6:] ** 2), rel=1e-6)


def test_the_quadrature_is_exact_for_cubic_polynomials():
    x = np.linspace(0, 2, 11)
    assert np.sum(quadrature(11, 0.2) * (x**3 - x + 1)) == pytest.approx(4, abs=1e-12)


def test_the_reduced_model_gives_the_rates_of_change_of_the_flow(flow, run, basis):
    states = project(flow, basis, run)
    # Differences of sixth order, since a saved step is a sizeable part of a period.
    weights = np.array([-1, 9, -45, 0, 45, -9, 1]) / (60 * SAVE)
    rates = sum(w * states[i : len(states) - 6 + i] for i, w in enumerate(weights))
    model = assemble(flow, basis)
    extended = np.column_stack([np.ones(len(states)), states])[3:-3]
    j, k = np.triu_indices(21)
    found = (extended[:, j] * extended[:, k]) @ at_reynolds(model, 100).T
    assert np.all(found[:, 0] == 0)
    assert np.linalg.norm(found[:, 1:3] - rates[:, :2]) < 0.02 * np.linalg.norm(rates[:, :2])


def test_the_reduced_model_repeats_its_training_run(flow, run, basis):
    model = assemble(flow, basis)
    states = solve_reduced(model, project(flow, basis, run[0]), 100, 0.0, 0.1, 4, SAVES)
    errors = run_errors(flow, np.arange(SAVES + 1) * SAVE, basis.expand(states), run, 100)[1]
    # The model has its own differences, so on this coarse grid it does not repeat the run exactly.
    assert errors["late"] < 0.2 and errors["strouhal"] < 0.01


def test_damping_acts_on_the_last_modes_most():
    damping = eddy_damping(10, 0.5)
    assert damping[-1] == 0.5 and damping[0] == pytest.approx(0.005)
    assert np.all(np.diff(damping) > 0)


def test_dmd_continues_periodic_shedding(flow, run):
    steps = np.arange(SAVES + 1)
    predicted = forecast(flow, run[:51], 11, 10, steps)
    assert np.max(velocity_error(flow, predicted, run)[10:]) < 0.05
    with pytest.raises(ValueError, match="rank"):
        forecast(flow, run[:51], 11, 45, steps)


def test_dmd_gives_the_same_model_as_with_full_fields(flow, run):
    steps = np.arange(20, 40)
    coordinates = energy_coordinates(flow, run[:21])
    expected = fit(coordinates, 7).predict(steps)
    found = energy_coordinates(flow, forecast(flow, run[:21], 7, 0, steps))
    assert np.max(np.abs(found - expected)) < 1e-5 * np.max(np.abs(expected))


def test_the_dmd_window_starts_at_a_part_of_the_known_run(monkeypatch):
    asked = {}

    def record(flow, modes, rank, start, steps):
        asked.update(rank=rank, start=start, steps=steps.tolist())
        return modes[: len(steps)]

    monkeypatch.setattr("rom_benchmark.cylinder_linear.forecast", record)
    seen = np.zeros((11, 4, 8))
    predicted = dmd_predictor({"rank": 5, "start": 0.4}, 14)(seen, None)
    assert asked == {"rank": 5, "start": 4, "steps": [11, 12, 13, 14]} and len(predicted) == 15


def test_the_held_field_is_the_last_one_seen():
    seen = np.arange(3.0)[:, None, None] * np.ones((1, 2, 4))
    predicted = held(seen, None)
    assert len(predicted) == SAVES_2T + 1 and np.all(predicted[3:, :, 0] == 2)
    assert np.all(predicted[1, :, 0] == 1)


def test_a_tuning_table_has_one_cell_per_configuration():
    trials = [
        {"config": {"rank": r, "damping": d}, "score": None if r == 9 and d else r / 100}
        for r in (9, 5) for d in (0.0, 0.1)
    ]  # fmt: skip
    lines = tuning_table({"trials": trials}, "rank", "damping").splitlines()
    assert lines[0] == "| Rank | damping 0 | damping 0.1 |"
    assert lines[2:] == ["| 5 | 0.050 | 0.050 |", "| 9 | 0.090 | failed |"]


def test_a_forecast_shows_no_error_where_the_run_was_given():
    errors = {key: {"median": 0.5, "max": 1.0, "broken": 0} for key in ERRORS}
    assert error_row(errors) == ["0.5 / 1"] * 5
    assert error_row(errors, forecast=True) == ["given"] + ["0.5 / 1"] * 4
