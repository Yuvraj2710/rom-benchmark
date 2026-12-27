import numpy as np
import pytest
import torch

from rom_benchmark import failures
from rom_benchmark.burgers import grid
from rom_benchmark.coarse import predict_coarse
from rom_benchmark.datasets import SAVES
from rom_benchmark.evaluation import LAST
from rom_benchmark.failures import (
    beyond, linear_map_error, one_step_errors, profile, seen_subspace_error, steepest, viscosity_variants, wrong_viscosity,
)  # fmt: skip
from rom_benchmark.training import Stepper

X = grid(1024)
STEPS = np.arange(SAVES + 1)[:, np.newaxis]


def test_steepest_slope_and_share_of_high_modes():
    u = np.array([[np.sin(X), 3 * np.sin(2 * X)], [np.cos(X), 0 * X]])
    assert steepest(u) == pytest.approx([6, 1])
    assert beyond(3 * np.sin(2 * X) + 4 * np.sin(40 * X), 31) == pytest.approx(0.8)
    assert beyond(np.sin(31 * X), 31) < 1e-12


def test_subspace_error_is_zero_inside_and_one_outside_the_seen_span():
    inside = 0.99**STEPS * np.sin(X)
    outside = np.where(STEPS <= LAST, np.sin(X), np.cos(X))
    errors = seen_subspace_error(np.array([inside, outside]), 1)
    assert errors == pytest.approx([0, 1], abs=1e-10)


def test_linear_map_error_shows_a_change_of_dynamics_inside_the_span():
    decay = np.where(STEPS <= LAST, 0.99**STEPS, 0.99**LAST * 0.9 ** (STEPS - LAST))
    steady, changed = 0.99**STEPS * np.sin(X), decay * np.sin(X)
    assert linear_map_error(steady, 1) == pytest.approx((0, 0), abs=1e-12)
    # The map still multiplies by 0.99 when the field is multiplied by 0.9.
    assert linear_map_error(changed, 1) == pytest.approx((0, 0.1), abs=1e-12)


def test_one_step_errors_restart_from_the_truth():
    class Zero(torch.nn.Module):
        def forward(self, u, nu):
            return 0 * u[:, None]

    u = np.array([0.5 ** np.arange(4)[:, None] * np.sin(X)])
    # Keeping the field when it should halve is an error of one at every step.
    assert np.allclose(one_step_errors(Stepper(Zero(), 1.0), u, np.array([0.1])), 1, atol=1e-6)


def test_wrong_viscosity_is_found():
    initial, nu = np.array([np.sin(X), np.cos(X)]), np.array([0.05, 0.08])
    prediction = predict_coarse(initial, 1.1 * nu, {"points": 512, "steps_per_save": 1})
    left, factor = wrong_viscosity(prediction, viscosity_variants(initial, nu), failures.EARLY)
    assert np.all(factor == 1.1)
    assert np.all(left < 1e-10)


def test_profile_takes_the_worst_run_of_the_window():
    errors = np.zeros((2, SAVES + 1))
    errors[0, 3], errors[1, LAST + 5] = 9, 1
    u = np.ones((2, SAVES + 1, 8))
    worst = profile(u, 2 * u, errors, failures.LATE)
    assert (worst["run"], worst["error"]) == (1, 1)
    assert worst["time"] == pytest.approx(2.1)
