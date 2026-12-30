import numpy as np
import pytest

from rom_benchmark.cylinder import Grid, disturbance, solve
from rom_benchmark.cylinder_fields import Flow, move, to_fields, to_modes, wall_forces

GRID = Grid(64, 80, 20.0, 15.0)


@pytest.fixture(scope="module")
def run():
    return solve(GRID, 100, 0.01, 4, 0.5, disturbance(GRID), saves_per_field=1)


def test_forces_are_those_of_the_solver(run):
    drag, lift = Flow(GRID).forces(to_modes(run.fields[1:]), 100)
    assert np.allclose(drag, run.drag, rtol=1e-12) and np.allclose(lift, run.lift, atol=1e-12)
    both = Flow(GRID).forces(to_modes(np.stack([run.fields, run.fields])), np.array([100, 50]))[0]
    assert np.allclose(both[1], 2 * both[0])


def test_the_velocity_sticks_to_the_wall_and_becomes_the_free_stream(run):
    flow = Flow(GRID)
    outward, along = flow.velocity(to_modes(run.last))
    assert np.max(np.abs(outward[0])) < 1e-13
    # The mean has no condition of its own, so its error is that of the differences.
    assert np.max(np.abs(along[0, 1:])) < 1e-12 and abs(along[0, 0]) < 1e-3
    angle = 2 * np.pi * np.arange(GRID.angles) / GRID.angles
    assert np.max(np.abs(to_fields(outward, GRID.angles)[-1] - np.cos(angle))) < 0.02


def test_the_velocity_of_a_known_flow():
    # The first mode of psi is a power of r times exp(-r^2), whose Laplacian is known.
    grid = Grid(16, 200, 8.0, 8.0)
    r = grid.radii()[:, None]
    q = r**2 - 0.25
    angle = 2 * np.pi * np.arange(16) / 16
    psi = q**2 * np.exp(-(r**2))
    first = (4 * r * q - 2 * r * q**2) * np.exp(-(r**2))
    second = (4 * q + 8 * r**2 - 2 * q**2 - 8 * r**2 * q) * np.exp(-(r**2)) - 2 * r * first
    vorticity = -(second + first / r - 4 * psi / r**2) * np.sin(2 * angle)
    outward, along = (to_fields(v, 16) for v in Flow(grid).velocity(to_modes(vorticity), stream=0))
    assert np.max(np.abs(outward - 2 * psi / r * np.cos(2 * angle))) < 1e-6
    assert np.max(np.abs(along + first * np.sin(2 * angle))) < 1e-6
    # The norm is the integral of the squared velocity over the area.
    area = np.gradient(np.log(r[:, 0])) * r[:, 0] ** 2 * 2 * np.pi / 16
    expected = np.sqrt(np.sum((outward**2 + along**2) * area[:, None]))
    assert Flow(grid).norm(to_modes(vorticity)) == pytest.approx(expected, rel=1e-3)


def test_the_norm_is_that_of_the_velocity(run):
    flow = Flow(GRID)
    modes = to_modes(run.last - run.fields[0])
    outward, along = flow.velocity(modes, stream=0)
    r = GRID.radii()
    weight = 2 * np.pi * flow.spacing * r**2 * (r <= 15)
    weight[[0, np.flatnonzero(r <= 15)[-1]]] *= 0.5
    squares = np.mean(to_fields(outward, 64) ** 2 + to_fields(along, 64) ** 2, axis=-1)
    assert flow.norm(modes) == pytest.approx(np.sqrt(np.sum(weight * squares)), rel=1e-6)


def test_fields_move_between_grids(run):
    smooth = solve(GRID, 40, 0.01, 10, 10).last
    fine = Grid(96, 159, 20.0, 15.0)
    there = move(smooth, GRID, fine)
    assert there.shape == (159, 96)
    assert np.max(np.abs(move(there, fine, GRID) - smooth)) < 1e-4 * np.max(np.abs(smooth))
    # Every second ring of the fine grid is one of the coarse grid.
    assert np.allclose(to_fields(to_modes(there[::2]), 64), smooth, atol=1e-10)
    with pytest.raises(ValueError, match="domains"):
        move(smooth, GRID, Grid(64, 80, 30.0, 20.0))


def test_pressure_and_friction_add_up_to_the_force(run):
    modes = to_modes(run.fields[1:])
    pressure, friction = wall_forces(modes, 100, Flow(GRID).spacing)
    drag, lift = Flow(GRID).forces(modes, 100)
    assert np.allclose((pressure + friction).imag, drag) and np.allclose((pressure + friction).real, lift)
    # At this Reynolds number most of the drag comes from the pressure, and both parts pull downstream.
    assert np.all(pressure.imag > friction.imag) and np.all(friction.imag > 0)
