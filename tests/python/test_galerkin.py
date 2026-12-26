import numpy as np
import pytest

from rom_benchmark.galerkin import assemble, pairs
from rom_benchmark.pod import cutoff, low_pass

POINTS, RANK = 96, 12


@pytest.fixture
def model():
    # Random modes, so that the test does not rely on any special structure.
    noise = low_pass(np.random.default_rng(1).normal(size=(RANK, POINTS)))
    return assemble(np.linalg.qr(noise.T)[0])


@pytest.fixture
def state():
    return np.random.default_rng(2).normal(size=RANK)


def full_right_hand_side(u, nu):
    """The full equation in Fourier space, written independently of assemble."""
    k = np.arange(POINTS // 2 + 1)
    flux = np.fft.rfft(u**2 / 2)
    flux[cutoff(POINTS) + 1 :] = 0
    return np.fft.irfft(-1j * k * flux - nu * k**2 * np.fft.rfft(u), n=POINTS)


def test_matches_direct_projection_of_the_full_equation(model, state):
    nu = 0.03
    expected = model.basis.T @ full_right_hand_side(model.basis @ state, nu)
    actual = -nu * model.rates * state + model.quadratic @ pairs(state)
    assert np.allclose(actual, expected, rtol=0, atol=1e-12 * np.max(np.abs(expected)))


def test_convection_neither_adds_nor_removes_energy(model, state):
    rate = model.quadratic @ pairs(state)
    assert np.linalg.norm(rate) > 0.1
    assert abs(state @ rate) < 1e-13 * np.linalg.norm(state) * np.linalg.norm(rate)


def test_basis_is_orthonormal_and_spans_the_given_modes(model):
    assert np.allclose(model.basis.T @ model.basis, np.eye(RANK), atol=1e-13)
    noise = low_pass(np.random.default_rng(1).normal(size=(RANK, POINTS)))
    assert np.allclose((noise @ model.basis) @ model.basis.T, noise, atol=1e-12)


def test_operator_sizes_do_not_depend_on_the_grid(model):
    assert model.rates.shape == (RANK,)
    assert model.quadratic.shape == (RANK, RANK * (RANK + 1) // 2)
    assert np.all(model.rates >= 0)
