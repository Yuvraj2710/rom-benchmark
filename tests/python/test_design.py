import numpy as np

from rom_benchmark import benchmark
from rom_benchmark.burgers import grid, random_fields, solve
from rom_benchmark.design import horizon, shock_times
from rom_benchmark.results import REPO, read_results


def test_shock_time_of_a_sine_is_known():
    x = grid(64)
    times = shock_times(np.array([np.sin(x), 0.5 * np.sin(2 * x), 0.25 * np.sin(x)]))
    assert np.allclose(times, [1.0, 1.0, 4.0], rtol=1e-12)


def test_horizon_rounds_up_to_a_power_of_two():
    assert horizon(np.full(10, 0.7))[0] == 2.0
    assert horizon(np.full(10, 0.4))[0] == 1.0


def test_settings_follow_from_the_recorded_study():
    study = read_results(REPO / "results/design_study.json")["data"]
    assert study["horizon"]["T"] == benchmark.T
    assert study["chosen"] == {"points": benchmark.POINTS, "dt": benchmark.DT}


def test_settings_meet_the_tolerance_on_a_field():
    # One field, so that the recorded study is not only trusted but spot-checked.
    end, nu = 2 * benchmark.T, 0.01
    coarse, fine = (random_fields(benchmark.SEED, 9, 1, n)[0] for n in (benchmark.POINTS, 4096))
    actual = solve(coarse, nu, benchmark.DT, round(end / 4 / benchmark.DT), 4)
    reference = solve(fine, nu, 5e-4, round(end / 4 / 5e-4), 4)
    assert np.max(np.abs(actual - reference[:, ::2])) < 1e-6
