"""The C++ solver for the flow past a cylinder, called from Python.

Lengths are in diameters and velocities in units of the free stream.
"""

import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rom_benchmark.burgers import run_program

WALL = 0.5


@dataclass(frozen=True)
class Grid:
    angles: int
    rings: int
    outer: float = 30.0
    sponge: float = 20.0  # vorticity is damped beyond this radius

    def radii(self):
        return WALL * (self.outer / WALL) ** (np.arange(self.rings) / (self.rings - 1))

    def points(self):
        """x and y of shape (rings, angles)."""
        angle = 2 * np.pi * np.arange(self.angles) / self.angles
        return self.radii()[:, None] * np.cos(angle), self.radii()[:, None] * np.sin(angle)


@dataclass(frozen=True)
class History:
    time: np.ndarray
    drag: np.ndarray
    lift: np.ndarray
    wake: np.ndarray
    fields: np.ndarray  # vorticity [time, ring, angle], from the initial one on

    @property
    def last(self):
        return self.fields[-1]


def disturbance(grid):
    """A weak vortex behind the cylinder, off the axis. Without one, shedding starts late."""
    x, y = grid.points()
    return 0.5 * np.exp(-((x - 1.0) ** 2 + (y - 0.3) ** 2) / 0.05)


def solve(grid, reynolds, dt, end, save_every, initial=None, saves_per_field=None):
    """Forces and wake length up to a time, from rest or from a vorticity field.

    Only the first and the last field are kept unless a number of saves is given.
    """
    initial = np.zeros((grid.rings, grid.angles)) if initial is None else initial
    steps, saves = round(save_every / dt), round(end / save_every)
    if not np.isclose(steps * dt, save_every) or not np.isclose(saves * save_every, end):
        raise ValueError("the times do not fit together")
    with tempfile.TemporaryDirectory() as name:
        source, history, fields = (Path(name, f"{x}.npy") for x in ("initial", "history", "fields"))
        np.save(source, np.ascontiguousarray(initial, dtype="<f8"))
        run_program("cylinder_solve", source, history, fields, grid.outer, grid.sponge,
                    repr(float(reynolds)), repr(float(dt)), steps, saves, saves_per_field or saves)  # fmt: skip
        return History(*np.load(history).T, np.load(fields).reshape(-1, grid.rings, grid.angles))


def cycles(time, signal):
    """Times at which the signal passes its mean upwards, between the samples."""
    s = signal - np.mean(signal)
    i = np.flatnonzero((s[:-1] < 0) & (s[1:] >= 0))
    return time[i] - s[i] * (time[i + 1] - time[i]) / (s[i + 1] - s[i])


def shedding(history, start):
    """Strouhal number, mean drag and lift amplitude over whole periods after a time.

    The drift compares the lift amplitude of the first and the last period. It
    is small once the shedding is periodic.
    """
    late = history.time >= start
    time, drag, lift = history.time[late], history.drag[late], history.lift[late]
    passes = cycles(time, lift)
    if len(passes) < 3:
        raise ValueError("fewer than two periods")
    whole = (time >= passes[0]) & (time < passes[-1])
    amplitudes = [np.ptp(lift[(time >= a) & (time < b)]) / 2 for a, b in zip(passes, passes[1:])]
    return {
        "strouhal": float((len(passes) - 1) / (passes[-1] - passes[0])),
        "drag": float(np.mean(drag[whole])),
        "lift": float(np.mean(amplitudes)),
        "drift": float(abs(amplitudes[-1] / amplitudes[0] - 1)),
        "periods": len(passes) - 1,
    }
