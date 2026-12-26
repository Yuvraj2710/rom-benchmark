import numpy as np
import pytest

from rom_benchmark import evaluation
from rom_benchmark.burgers import grid
from rom_benchmark.evaluation import LAST, measure, predict_dmd, tune_dmd
from rom_benchmark.galerkin import assemble
from rom_benchmark.pod import fourier_basis
from rom_benchmark.tuning import BUDGET

X = grid(64)


@pytest.fixture
def runs():
    """Two decaying waves over all saved times. A rank of 2 is exact."""
    t = np.arange(evaluation.SAVES + 1)[:, np.newaxis]
    return np.array([0.99**t * np.sin(k * X - 0.05 * t) for k in (1, 2)])


def test_dmd_continues_runs_it_saw_up_to_the_horizon(runs):
    prediction = predict_dmd(runs[:, : LAST + 1], 2)
    assert prediction.shape == runs.shape
    assert np.max(np.abs(prediction - runs)) < 1e-9


def test_dmd_tuning_never_sees_later_times(runs):
    broken = runs.copy()
    broken[:, LAST + 1 :] = np.nan
    record = tune_dmd(broken)
    assert record["chosen"]["rank"] >= 2
    assert len(record["trials"]) <= BUDGET


def test_search_spaces_fit_the_budget():
    assert len(evaluation.POD_RANKS) * len(evaluation.POD_STRENGTHS) <= BUDGET
    assert len(evaluation.DMD_RANKS) <= BUDGET


def test_galerkin_prediction_keeps_the_order_of_runs():
    method = object.__new__(evaluation.PodGalerkin)
    method._models = {5: assemble(fourier_basis(64, 5))}
    initial = np.array([a * np.sin(X) for a in (0.1, 0.2, 0.3, 0.4, 0.5)])
    prediction = method.predict(initial, np.full(5, 0.1), {"rank": 5, "damping": 0.0}, 2)
    assert np.allclose(prediction[:, 0], initial, atol=1e-13)


def test_measure_marks_broken_times_as_none(runs):
    broken = runs.copy()
    broken[:, -1] = np.inf
    result = measure(broken, runs)
    assert result["relative_l2_over_time"]["median"][-1] is None
    assert result["windows"]["relative_l2"]["(T, 2T]"]["broken"] == 2
    assert result["windows"]["relative_l2"]["[0, T]"]["max"] == 0
