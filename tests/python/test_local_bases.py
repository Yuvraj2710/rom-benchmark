import numpy as np
import pytest

from rom_benchmark import local_bases
from rom_benchmark.burgers import grid, solve
from rom_benchmark.datasets import SAVES
from rom_benchmark.galerkin import solve_reduced
from rom_benchmark.local_bases import (
    PUBLISHED, build, choose, evaluate_once, first_step, operations, predict, ranks, second_step,
    steepness, time_run,
)  # fmt: skip
from rom_benchmark.operations import pod_galerkin, reduced_stage
from rom_benchmark.pod import low_pass
from rom_benchmark.results import read_results
from rom_benchmark.retest import NEW

POINTS, NU = 128, np.array([0.03, 0.06, 0.1])
TWO = {"groups": 2, "growth": 1.7}


@pytest.fixture(scope="module")
def runs():
    x = grid(POINTS)
    fields = [np.sin(x) + 0.5 * np.cos(2 * x + 1), np.sin(2 * x), 0.7 * np.cos(x) - 0.4 * np.sin(3 * x)]
    return np.array([solve(f, nu, 0.005, 4, SAVES) for f, nu in zip(fields, NU)])


@pytest.fixture(scope="module")
def snapshots(runs):
    return low_pass(runs.reshape(-1, POINTS))


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(local_bases, "RANK", 21)


def test_steepness_of_a_wave_is_its_wavenumber_squared():
    x = grid(POINTS)
    assert np.allclose(steepness(np.array([np.sin(3 * x), 1e-3 * np.cos(7 * x)])), [9, 49])


def test_ranks_use_the_work_of_one_basis_and_not_more():
    assert ranks(1, 1.0) == [81]
    for config in first_step():
        found = ranks(**config)
        work = np.mean([reduced_stage(r) for r in found]) / reduced_stage(81)
        assert 0.85 < work <= 1
        assert all(r % 2 for r in found) and found == sorted(found)
        assert found[-1] / found[0] == pytest.approx(config["growth"], rel=0.06)


def test_one_group_is_the_published_model(runs, snapshots, small):
    local = build(snapshots, PUBLISHED)
    (model,) = local.models
    fields, groups = predict(local, runs[:, 0], NU)
    states = solve_reduced(model, runs[:, 0], NU, local_bases.ROM_DT, 2, SAVES)
    # The C++ test asks for equal bits. Here NumPy rounds products of other shapes differently.
    assert np.max(np.abs(fields - states @ model.basis.T)) < 1e-12
    assert not groups.any()
    assert np.all(operations(local, groups, POINTS) == pod_galerkin(21, 2, SAVES, POINTS))


def test_groups_have_equal_size_and_are_ordered(snapshots, small):
    local = build(snapshots, {"groups": 3, "growth": 1.0})
    counts = np.bincount(np.digitize(steepness(snapshots), local.limits))
    assert np.ptp(counts) <= 1
    assert np.all(np.diff(local.limits) > 0)


# Fourier modes know nothing about these runs, so the same rank resolves less.
@pytest.mark.parametrize("fourier, tolerance", [(False, 1e-3), (True, 0.1)])
def test_switching_keeps_the_model_close_and_never_adds_energy(
    runs, snapshots, monkeypatch, fourier, tolerance
):
    monkeypatch.setattr(local_bases, "RANK", 41)
    local = build(snapshots, TWO, fourier)
    fields, groups = predict(local, runs[:, 0], NU)
    assert set(groups.ravel()) == {0, 1}
    energy = np.sum(fields**2, axis=2)
    assert np.all(energy[:, 1:] <= energy[:, :-1] * (1 + 1e-12))
    error = np.linalg.norm(fields - runs, axis=2) / np.linalg.norm(runs, axis=2)
    assert np.max(error) < tolerance


def test_the_group_follows_the_steepness_of_the_predicted_field(runs, snapshots, small):
    local = build(snapshots, TWO, fourier=True)
    fields, groups = predict(local, runs[:, 0], NU)
    # Fourier modes hold the derivatives exactly, so the grid gives the same measure.
    value = steepness(fields)[:, :-1]
    limit = local.limits[0]
    assert np.all(groups[:, 1:][value > limit * (1 + 1e-9)] == 1)
    assert np.all(groups[:, 1:][value < limit * (1 - local_bases.MARGIN) * (1 - 1e-9)] == 0)


def test_operations_count_checks_and_transfers(runs, snapshots, small):
    local = build(snapshots, TWO)
    small_rank, large = (m.rank for m in local.models)
    groups = np.zeros((2, SAVES + 1), dtype=int)
    groups[1, 1:] = 1
    calm, moved = operations(local, groups, POINTS)
    assert calm > pod_galerkin(small_rank, 2, SAVES, POINTS)
    difference = pod_galerkin(large, 2, SAVES, POINTS) - pod_galerkin(small_rank, 2, SAVES, POINTS)
    # The first field and its projection still belong to the small basis.
    first = 4 * POINTS * (large - small_rank)
    # The check before the first step still happens in it as well.
    checks = 5 * (SAVES - 1) * (large - small_rank)
    assert moved - calm == difference - first + checks + 2 * small_rank * large


def test_the_second_step_takes_ties_and_always_the_published_model():
    scored = [(PUBLISHED, 5.0), *zip(first_step(), [1, 1.1, 1.3, 1.19, 1.05, 1.15, 1.18, 1.12, 9])]
    configs = second_step(scored)
    assert configs[0] == PUBLISHED
    assert configs[1:] == [first_step()[i] for i in (0, 4, 1, 7, 5)]


def test_the_choice_is_made_at_low_viscosity_among_ties():
    a, b, c, *_ = first_step()
    scored = [(PUBLISHED, 2.0), (a, 1.0), (b, 1.1), (c, 1.3)]
    assert choose(scored, [(PUBLISHED, 0.1), (a, 0.5), (b, 0.4), (c, 0.2)]) == b
    assert choose([(PUBLISHED, 1.1), (a, 1.0)], [(PUBLISHED, 0.1), (a, 0.5)]) == PUBLISHED


def test_a_run_can_be_timed(runs, snapshots, small):
    seconds = time_run(build(snapshots, TWO), runs[0, 0], NU[0], 3, saves=20)
    assert len(seconds) == 3 and min(seconds) > 0


def test_the_test_splits_are_measured_once(runs, small, tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(local_bases, "load_split", lambda name: asked.append(name) or (runs, NU))
    path = tmp_path / "evaluation.json"
    evaluate_once(TWO, path, 1)
    assert asked == ["train", *NEW.values()]
    for split in read_results(path)["data"]["splits"].values():
        assert set(split) == {"published", "chosen", "fourier_groups", "fourier"}
        for model in split.values():
            errors = model["runs"]["relative_l2"]["[0, T]"]
            assert max(errors) == model["windows"]["relative_l2"]["[0, T]"]["max"]
            assert sum(model["time_in_group"]) == pytest.approx(1)
    with pytest.raises(FileExistsError, match="only once"):
        evaluate_once(TWO, path, 1)
    with pytest.raises(ValueError, match="nothing to test"):
        evaluate_once(PUBLISHED, tmp_path / "other.json", 1)


def test_fourier_modes_give_the_full_solver_on_a_coarse_grid(runs, snapshots, small):
    # A grid of 32 points keeps the wavenumbers up to 10, which are 21 modes.
    fields, _ = predict(build(snapshots, PUBLISHED, fourier=True), runs[:, 0], NU, 50)
    for field, run, nu in zip(fields, runs, NU):
        coarse = solve(run[0, ::4], nu, local_bases.ROM_DT, local_bases.STEPS, 50, POINTS)
        assert np.max(np.abs(field - coarse)) < 1e-12
