import numpy as np
import pytest

from rom_benchmark.cylinder import Grid, History, cycles, disturbance, shedding, solve
from rom_benchmark.cylinder_verification import domain, separation


def test_the_grid_starts_at_the_wall_and_ends_at_the_outer_radius():
    x, y = Grid(16, 9, 8.0, 6.0).points()
    r = np.hypot(x, y)
    assert r[0] == pytest.approx(0.5) and r[-1] == pytest.approx(8.0)
    assert np.allclose(r[1:, 0] / r[:-1, 0], 2**0.5)
    assert y[0, 4] == pytest.approx(0.5)  # angles count from the axis towards y


def test_fields_keep_their_orientation():
    # Next to nothing moves in a tiny step, so the vortex must stay where it was.
    # The sudden start puts a thin layer of strong vorticity at the wall.
    grid = Grid(64, 60, 20.0, 15.0)
    field = disturbance(grid)
    history = solve(grid, 100, 1e-6, 1e-6, 1e-6, field)
    away = np.where(grid.radii()[:, None] > 0.8, history.last, 0)
    ring, angle = np.unravel_index(np.argmax(away), away.shape)
    x, y = (p[ring, angle] for p in grid.points())
    assert abs(x - 1.0) < 0.1 and abs(y - 0.3) < 0.1


def test_steady_flow_has_drag_a_wake_and_no_lift():
    history = solve(Grid(64, 60, 20.0, 15.0), 30, 0.02, 40, 1.0)
    assert history.time[-1] == pytest.approx(40) and len(history.time) == 40
    assert 1.5 < history.drag[-1] < 2.0 and 1.0 < history.wake[-1] < 2.0
    assert np.max(np.abs(history.lift)) < 1e-10
    assert 120 < separation(history.last[0]) < 140


def test_times_must_fit():
    with pytest.raises(ValueError, match="fit"):
        solve(Grid(64, 60), 30, 0.03, 1.0, 0.1)


def test_shedding_is_measured_over_whole_periods():
    time = np.arange(0, 80, 0.1)
    phase = 2 * np.pi * 0.17 * time + 0.4
    grown = 0.02 + 0.3 * np.sin(phase)
    late = History(time, 1.3 + 0.01 * np.sin(2 * phase), grown, time, None)
    found = shedding(late, 20)
    assert found["strouhal"] == pytest.approx(0.17, rel=1e-4)
    assert found["drag"] == pytest.approx(1.3, abs=1e-4)
    assert found["lift"] == pytest.approx(0.3, rel=2e-3)
    assert found["drift"] < 5e-3
    with pytest.raises(ValueError, match="two periods"):
        shedding(late, 75)


def test_cycles_lie_between_the_samples():
    time = np.arange(0, 10, 0.05)
    assert np.allclose(cycles(time, np.sin(2 * (time - 0.33)))[:2], [0.33, 0.33 + np.pi], atol=0.02)


def test_separation_is_where_the_wall_vorticity_changes_sign():
    angle = 2 * np.pi * np.arange(64) / 64
    # Odd in the angle, with a sign change 50 degrees from the rear.
    wall = np.sin(angle) * (np.cos(angle) - np.cos(np.radians(50)))
    assert separation(wall) == pytest.approx(130, abs=0.01)


def test_domains_differ_in_size_only():
    small, large = domain(64, 10.0), domain(64, 40.0)
    spacing = [np.log(g.radii()[1] / g.radii()[0]) for g in (small, large)]
    assert spacing[0] == pytest.approx(spacing[1], rel=0.01)
    assert (small.outer, large.outer) == (15.0, 60.0)
