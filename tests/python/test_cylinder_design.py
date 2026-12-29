import numpy as np
import pytest

from rom_benchmark.cylinder import Grid, disturbance, solve
from rom_benchmark.cylinder_design import (
    TOLERANCE, TRAINED, WAIT, coarsest, settling_time, start, velocity_error,
)  # fmt: skip
from rom_benchmark.cylinder_fields import Flow, to_modes


def test_starts_repeat_and_stay_in_their_ranges():
    starts = [start(0, i) for i in range(200)]
    assert starts == [start(0, i) for i in range(200)] and starts[0] != start(1, 0)
    reynolds, wait = np.array(starts).T
    assert TRAINED[0] <= reynolds.min() < 65 and 135 < reynolds.max() <= TRAINED[1]
    assert WAIT[0] <= wait.min() and wait.max() <= WAIT[1]
    assert np.allclose(wait * 10, np.round(wait * 10))


def test_settling_ends_with_the_last_weak_period():
    time = np.arange(0, 100, 0.05)
    grown = 1 - 0.5 * np.exp(-time / 10)
    # Five percent are left after ten times the logarithm of ten, plus up to one period.
    found = settling_time(time, grown * np.sin(2 * np.pi * time / 5))
    assert 10 * np.log(10) - 5 < found < 10 * np.log(10) + 5
    assert settling_time(time, np.sin(time)) == 0


def test_error_of_the_mean_flow_is_one():
    grid = Grid(48, 60, 20.0, 15.0)
    flow = Flow(grid)
    modes = to_modes(solve(grid, 100, 0.02, 8, 0.4, disturbance(grid), 1).fields)
    late = modes[len(modes) // 2 :]
    errors = velocity_error(flow, np.broadcast_to(late.mean(axis=0), modes.shape), modes)
    assert np.sqrt(np.mean(errors[len(modes) // 2 :] ** 2)) == pytest.approx(1)
    assert np.max(velocity_error(flow, modes, modes)) == 0


def test_the_coarsest_setting_within_the_tolerance_wins():
    good, bad = TOLERANCE / 2, TOLERANCE * 2
    assert coarsest({"rings": [1, 2, 3], "errors": [[good, bad], [good, good], [good]]}, "rings") == 2
    assert coarsest({"rings": [1], "errors": [[bad]]}, "rings") is None
    # A run that blew up has no error, and its setting is never chosen.
    assert coarsest({"rings": [1, 2], "errors": [[good, None], [good]]}, "rings") == 2
