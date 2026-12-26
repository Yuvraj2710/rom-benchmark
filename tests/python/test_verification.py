import numpy as np
import pytest

from rom_benchmark.burgers import cole_hopf_quadrature, cole_hopf_wave, grid, solve
from rom_benchmark.verification import general_error, orders, wave_error


def test_quadrature_reproduces_the_closed_form_solution():
    # The closed form for steepness s has U0 = -2 nu log(1 + s cos x), whose
    # Fourier series is known: u0 = 4 nu sum_k (-1)^(k+1) r^k sin(kx).
    nu, r = 0.05, 0.5
    steepness = 2 * r / (1 + r**2)
    k = np.arange(1, 61)
    sines = 4 * nu * (-1.0) ** (k + 1) * r**k
    x = grid(16)
    exact = cole_hopf_wave(x, 1.5, nu, steepness)
    actual = cole_hopf_quadrature(x, 1.5, nu, sines, np.zeros(60))
    assert np.max(np.abs(actual - exact)) < 1e-13


def test_time_order_is_four():
    observed = orders([wave_error(512, steps) for steps in (300, 600, 1200)])
    assert all(abs(order - 4) < 0.15 for order in observed), observed


def test_spatial_error_falls_exponentially():
    coarse, medium, fine = (wave_error(n, 2000) for n in (64, 128, 256))
    # Doubling N squares an exponentially small factor, so the second drop is
    # far larger than the first. A fixed order would give equal drops.
    assert medium < coarse / 5
    assert medium / fine > 5 * coarse / medium


@pytest.mark.parametrize("end_time", [0.5, 2.0])
def test_general_solution_at_the_lowest_viscosity(end_time):
    assert general_error(2048, round(4000 * end_time), end_time) < 1e-9


def test_solver_failure_is_raised():
    with pytest.raises(RuntimeError, match="not finite"):
        solve(100 * np.sin(grid(64)), 1e-6, 10.0, 50)
