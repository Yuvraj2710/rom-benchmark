import numpy as np
import pytest

from rom_benchmark.cylinder import Grid, disturbance, solve
from rom_benchmark.cylinder_fields import Flow, to_modes
from rom_benchmark.cylinder_metrics import run_errors, statistics, velocity_error

GRID = Grid(64, 60, 20.0, 15.0)
TIMES = np.arange(0, 80.1, 0.4)


@pytest.fixture(scope="module")
def flow():
    return Flow(GRID)


@pytest.fixture(scope="module")
def shedding_run():
    start = solve(GRID, 100, 0.01, 100, 100, disturbance(GRID)).last
    return to_modes(solve(GRID, 100, 0.01, 80, 0.4, start, 1).fields)


def test_statistics_of_a_known_signal():
    found = statistics(TIMES, 1.3 + 0.1 * np.sin(2 * TIMES), 0.02 + 0.5 * np.sin(TIMES))
    assert found["strouhal"] == pytest.approx(1 / (2 * np.pi), rel=1e-3)
    assert found["drag"] == pytest.approx(1.3, rel=2e-3)
    assert found["lift"] == pytest.approx(0.5, rel=1e-2)
    assert statistics(TIMES, TIMES, np.exp(-TIMES)) is None


def test_the_exact_flow_has_no_error(flow, shedding_run):
    curve, errors = run_errors(flow, TIMES, shedding_run, shedding_run, 100)
    assert np.all(curve == 0) and set(errors.values()) == {0}


def test_the_mean_flow_has_an_error_of_one_and_does_not_shed(flow, shedding_run):
    mean = shedding_run[101:].mean(axis=0)
    curve, errors = run_errors(flow, TIMES, np.broadcast_to(mean, shedding_run.shape), shedding_run, 100)
    assert np.sqrt(np.mean(curve[101:] ** 2)) == pytest.approx(1)
    assert np.isinf(errors["strouhal"]) and np.isinf(errors["lift"])


def test_a_shifted_phase_is_seen_in_the_velocity_alone(flow, shedding_run):
    # The mirror image of the flow is the flow half a period later.
    mirrored = -np.conj(shedding_run)
    curve, errors = run_errors(flow, TIMES, mirrored, shedding_run, 100)
    assert 1.5 < errors["late"] < 2.1
    assert errors["strouhal"] < 0.01 and errors["drag"] < 0.01 and errors["lift"] < 0.03


def test_a_broken_run_is_infinite_from_there_on(flow, shedding_run):
    broken = shedding_run.copy()
    broken[150:] = np.nan
    curve, errors = run_errors(flow, TIMES, broken, shedding_run, 100)
    assert np.all(curve[:150] == 0) and np.all(np.isinf(curve[150:]))
    assert errors["early"] == 0
    assert all(np.isinf(errors[key]) for key in ("late", "strouhal", "drag", "lift"))
    assert np.isfinite(velocity_error(flow, broken[:150], shedding_run[:150])).all()
