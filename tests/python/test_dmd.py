import numpy as np
import pytest
from pydmd import DMD

from rom_benchmark.burgers import grid, solve
from rom_benchmark.dmd import fit

X = grid(64)


@pytest.fixture
def linear_run():
    """Decaying travelling waves, which a linear map reproduces exactly."""
    t = np.arange(30)[:, np.newaxis]
    return 0.97**t * np.sin(X - 0.1 * t) + 0.5 * 0.9**t * np.cos(3 * X - 0.4 * t)


@pytest.fixture
def burgers_run():
    return solve(np.sin(X) + 0.4 * np.cos(2 * X), 0.1, 0.005, 10, 40)


def test_recovers_a_linear_system_and_continues_it(linear_run):
    model = fit(linear_run[:15], 4)
    expected = [0.97 * np.exp(0.1j), 0.97 * np.exp(-0.1j), 0.9 * np.exp(0.4j), 0.9 * np.exp(-0.4j)]
    distance = np.abs(model.eigenvalues[:, np.newaxis] - expected)
    assert np.max(np.min(distance, axis=0)) < 1e-10
    assert np.max(np.abs(model.predict(np.arange(30)) - linear_run)) < 1e-10


@pytest.mark.parametrize("rank", [2, 5, 8])
def test_agrees_with_pydmd(burgers_run, rank):
    reference = DMD(svd_rank=rank, exact=True, opt=False).fit(burgers_run[:21].T)
    reference.dmd_time["tend"] = 40
    model = fit(burgers_run[:21], rank)
    assert np.allclose(np.sort_complex(model.eigenvalues), np.sort_complex(reference.eigs), atol=1e-9)
    actual = model.predict(np.arange(41))
    assert np.max(np.abs(actual - reference.reconstructed_data.real.T)) < 1e-8


def test_rank_is_checked(burgers_run):
    for rank in (0, 21):
        with pytest.raises(ValueError, match="rank"):
            fit(burgers_run[:21], rank)
