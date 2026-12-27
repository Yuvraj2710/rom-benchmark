"""The C++ Burgers solver called from Python, and exact solutions to check it."""

import subprocess
import tempfile
from pathlib import Path

import numpy as np

from rom_benchmark.results import cpp_program


def grid(points):
    return 2 * np.pi * np.arange(points) / points


def run_program(program, *arguments):
    done = subprocess.run(
        [cpp_program(program), *map(str, arguments)], capture_output=True, text=True
    )
    if done.returncode:
        raise RuntimeError(done.stderr.strip())
    return done.stdout


def solve(initial, nu, dt, steps_per_save, saves=1, output_points=None):
    """Snapshots of shape (saves + 1, points) from the C++ solver.

    They are on the grid of the initial field unless output_points is given.
    """
    with tempfile.TemporaryDirectory() as folder:
        source, target = Path(folder, "initial.npy"), Path(folder, "snapshots.npy")
        np.save(source, np.asarray(initial, dtype="<f8")[np.newaxis, :])
        # repr of a Python float reads back as the same double.
        numbers = [repr(float(nu)), repr(float(dt)), steps_per_save, saves]
        if output_points is not None:
            numbers.append(output_points)
        run_program("burgers_solve", source, target, *numbers)
        return np.load(target)


def random_fields(seed, split, count, points):
    """The random initial fields of the benchmark, one per row."""
    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder, "fields.npy")
        run_program("random_fields", target, seed, split, count, points)
        return np.load(target)


def cole_hopf_wave(x, t, nu, steepness, mean=0.0):
    """Exact solution from the heat solution 1 + s exp(-nu t) cos(x).

    The Cole-Hopf transform u = -2 nu phi_x / phi turns the heat equation into
    Burgers. The mean enters through Galilean invariance. The wave sharpens as
    the steepness s, between 0 and 1, approaches 1.
    """
    y = x - mean * t
    decay = steepness * np.exp(-nu * t)
    return mean + 2 * nu * decay * np.sin(y) / (1 + decay * np.cos(y))


def cole_hopf_quadrature(x, t, nu, sines, cosines, points=20001):
    """Solution at t > 0 for u0 = sum_k sines[k-1] sin(kx) + cosines[k-1] cos(kx).

    Cole-Hopf gives u as an average of u0(y) with the positive weight
    exp(-((x - y)^2 / (2 t) + U0(y)) / (2 nu)), where U0 is the integral of u0.
    All weights are positive, so nothing cancels even when they span hundreds
    of orders of magnitude. The integrand is smooth and vanishes at both ends,
    so the trapezoidal rule converges very fast.
    """
    k = np.arange(1, len(sines) + 1)[:, np.newaxis]
    a, b = np.asarray(sines)[:, np.newaxis], np.asarray(cosines)[:, np.newaxis]
    # U0 varies by at most this much. Beyond the reach below, a weight is under
    # exp(-50) of the largest one.
    variation = 2 * np.sum((np.abs(a) + np.abs(b)) / k)
    reach = np.sqrt(2 * t * (variation + 2 * nu * 50))
    offsets = np.linspace(-reach, reach, points)
    result = np.empty(len(x))
    for i, xi in enumerate(x):
        y = xi - offsets
        u0 = np.sum(a * np.sin(k * y) + b * np.cos(k * y), axis=0)
        potential = np.sum((b * np.sin(k * y) - a * np.cos(k * y)) / k, axis=0)
        exponent = -(offsets**2 / (2 * t) + potential) / (2 * nu)
        weight = np.exp(exponent - exponent.max())
        result[i] = np.sum(u0 * weight) / np.sum(weight)
    return result
