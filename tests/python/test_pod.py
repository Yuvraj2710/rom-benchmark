import numpy as np
import pytest
from sklearn.decomposition import PCA

from rom_benchmark.burgers import grid
from rom_benchmark.pod import cutoff, fourier_basis, low_pass, pod, project, rank_for_energy


@pytest.fixture
def snapshots():
    x, rng = grid(64), np.random.default_rng(0)
    modes = np.array([f(k * x) for k in (1, 2, 3) for f in (np.sin, np.cos)])
    return rng.normal(size=(200, 6)) * 0.5 ** np.arange(6) @ modes


def test_agrees_with_scikit_learn(snapshots):
    # PCA subtracts the mean, so the comparison does too.
    centred = snapshots - snapshots.mean(axis=0)
    modes, values = pod(centred)
    reference = PCA(n_components=6, svd_solver="full").fit(snapshots)
    assert np.allclose(values[:6], reference.singular_values_, rtol=1e-12)
    # Modes are unique up to sign.
    overlap = np.abs(np.sum(modes[:, :6] * reference.components_.T, axis=0))
    assert np.allclose(overlap, 1, atol=1e-12)


def test_modes_are_orthonormal(snapshots):
    modes, _ = pod(snapshots)
    assert np.allclose(modes.T @ modes, np.eye(modes.shape[1]), atol=1e-13)


def test_left_out_energy_is_the_squared_projection_error(snapshots):
    modes, values = pod(snapshots)
    for rank in (1, 3, 5):
        error = np.sum((snapshots - project(snapshots, modes[:, :rank])) ** 2)
        assert error == pytest.approx(np.sum(values[rank:] ** 2), rel=1e-10)


def test_rank_for_energy():
    values = np.sqrt([0.9, 0.09, 0.009, 0.001])
    assert rank_for_energy(values, 0.11) == 1
    assert rank_for_energy(values, 0.05) == 2
    assert rank_for_energy(values, 0.0) == 4


def test_low_pass_keeps_exactly_the_modes_of_the_solver():
    x = grid(64)
    assert cutoff(64) == 21
    kept = 1 + np.sin(21 * x)
    assert np.allclose(low_pass(kept + np.cos(22 * x)), kept, atol=1e-13)


def test_fourier_basis_is_orthonormal():
    basis = fourier_basis(64, 31)
    assert basis.shape == (64, 31)
    assert np.allclose(basis.T @ basis, np.eye(31), atol=1e-13)
