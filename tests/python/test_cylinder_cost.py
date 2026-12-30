from dataclasses import asdict

import numpy as np
import pytest

pytest.importorskip("torch")

from rom_benchmark import cylinder_cost  # noqa: E402
from rom_benchmark.cylinder_cost import (  # noqa: E402
    REFERENCE, galerkin_bytes, resting_model, resting_network,
)  # fmt: skip
from rom_benchmark.cylinder_data import STORED  # noqa: E402
from rom_benchmark.cylinder_evaluation import FLOW  # noqa: E402
from rom_benchmark.cylinder_fno_search import BASE, predictor  # noqa: E402
from rom_benchmark.cylinder_galerkin import energy_coordinates  # noqa: E402
from rom_benchmark.cylinder_linear import galerkin_predictor  # noqa: E402


@pytest.fixture(scope="module")
def field():
    angle = 2 * np.pi * np.arange(STORED.angles) / STORED.angles
    return np.exp(-STORED.radii())[:, None] * np.sin(angle)


def test_stand_ins_have_full_size_and_stay_at_rest(field):
    basis, model = resting_model(5)
    predicted = galerkin_predictor(basis, model, 0.0, 3, 4)(field, 100.0)
    assert predicted.shape == (4, STORED.rings, STORED.angles // 2 + 1)
    assert np.array_equal(predicted[0], predicted[-1]) and np.any(predicted[0])
    moved = predictor(resting_network(BASE).to("cpu"), 3)(field, 100.0)
    assert np.array_equal(moved[0], moved[-1]) and np.any(moved[0])


def test_the_stored_size_of_a_reduced_model():
    basis, model = resting_model(5)
    axes = energy_coordinates(FLOW, basis.modes)
    arrays = (basis.mean, basis.modes, axes, model.constant, model.linear, model.quadratic)
    assert galerkin_bytes(5) == sum(array.nbytes for array in arrays)


def test_the_study_times_every_method(monkeypatch, field):
    monkeypatch.setattr(cylinder_cost, "require_quiet_machine", lambda: 0.0)
    monkeypatch.setattr(cylinder_cost, "POD_RANKS", (3,))
    monkeypatch.setattr(cylinder_cost, "SAVES", 6)
    monkeypatch.setattr(cylinder_cost, "LAST", 3)
    monkeypatch.setattr(cylinder_cost, "example_run", lambda: np.stack([field * k for k in (3, 2, 1, 1)]))
    small = {"rings": 57, "angles": 32, "steps_per_save": 20}
    monkeypatch.setattr(cylinder_cost, "REFERENCE", small)
    monkeypatch.setattr(cylinder_cost, "solver", lambda c: lambda field, reynolds: field[None])
    monkeypatch.setattr(cylinder_cost, "network", lambda s: lambda field, reynolds: field[None])
    found = cylinder_cost.cost_study([small], asdict(BASE), {"rank": 1, "start": 0.0})
    timed = [found["reference"], found["solvers"][0], found["pod_galerkin"][0], found["fno"], found["dmd"]]
    assert all(entry["online"]["median"] > 0 for entry in timed)


def test_the_reference_is_the_solver_of_the_datasets():
    assert REFERENCE == {"rings": 281, "angles": 192, "steps_per_save": 80}
