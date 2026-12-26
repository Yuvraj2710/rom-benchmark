import numpy as np
import pytest

from rom_benchmark.burgers import cole_hopf_wave, grid
from rom_benchmark.metrics import (
    FRONT_WINDOW, derivative, energy_error, front_position_error, gradient_error,
    relative_l2, summarize,
)  # fmt: skip

X = grid(1024)
METRICS = (relative_l2, energy_error, gradient_error, front_position_error)


def front(shift=0.0):
    """A steep front like those at the lowest viscosity."""
    return cole_hopf_wave(X - shift, 0.0, nu=0.01, steepness=0.9995)


@pytest.mark.parametrize("metric", METRICS)
def test_exact_prediction_has_no_error(metric):
    assert abs(metric(front(), front())) < 1e-12


@pytest.mark.parametrize("metric", METRICS)
def test_broken_prediction_has_infinite_error(metric):
    reference = np.stack([front(), front()])
    predicted = reference.copy()
    predicted[1, 5] = np.nan
    errors = metric(predicted, reference)
    assert abs(errors[0]) < 1e-12 and errors[1] == np.inf


def test_relative_l2_of_a_shifted_sine():
    # |sin(x - a) - sin(x)| has norm 2 sin(a / 2) relative to |sin|.
    assert relative_l2(np.sin(X - 0.3), np.sin(X)) == pytest.approx(2 * np.sin(0.15), rel=1e-12)


def test_scaling_a_field_scales_energy_and_slope():
    assert energy_error(0.9 * front(), front()) == pytest.approx(0.81 - 1, rel=1e-10)
    assert gradient_error(0.9 * front(), front()) == pytest.approx(-0.1, rel=1e-10)


def test_derivative_is_exact_for_a_sine():
    assert np.max(np.abs(derivative(np.sin(7 * X)) - 7 * np.cos(7 * X))) < 1e-11


@pytest.mark.parametrize("shift", [0.0021, -0.0021, 0.05, -0.2])
def test_front_shift_is_measured_below_the_grid_spacing(shift):
    # The smallest shifts are a third of the grid spacing.
    assert front_position_error(front(shift), front()) == pytest.approx(abs(shift), abs=3e-4)


def test_front_position_ignores_a_stronger_shock_elsewhere():
    true = 1.0 * front(0.0) + 0.9 * front(2.0)
    swapped = 0.9 * front(0.0) + 1.0 * front(2.0)
    assert front_position_error(swapped, true) < 1e-2


def test_front_position_is_capped_and_periodic():
    assert front_position_error(np.zeros(1024), front()) <= FRONT_WINDOW
    # The front of this wave sits at pi. Move it next to the periodic boundary.
    edge = front_position_error(front(np.pi + 0.05), front(np.pi - 0.05))
    assert edge == pytest.approx(0.1, abs=1e-3)


def test_summary_counts_broken_runs():
    summary = summarize([0.1, -0.2, 0.3, np.inf])
    assert summary == {"median": 0.3, "p90": None, "max": None, "runs": 4, "broken": 1}
    with pytest.raises(ValueError):
        summarize([np.nan])
