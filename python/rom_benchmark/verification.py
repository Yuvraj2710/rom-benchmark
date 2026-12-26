"""Measured errors of the full-order solver against exact solutions."""

import numpy as np

from rom_benchmark.burgers import cole_hopf_quadrature, cole_hopf_wave, grid, solve

# A steep travelling wave, so that convection, diffusion and the mean all matter.
WAVE = {"nu": 0.1, "steepness": 0.99, "mean": 0.5}
END_TIME = 1.0

# Several modes with no symmetry, at the lowest viscosity in the benchmark.
GENERAL = {"nu": 0.01, "sines": [0.8, -0.3, 0.2], "cosines": [0.1, 0.4, -0.1]}


def wave_error(points, steps):
    """Maximum-norm error at the end time."""
    x = grid(points)
    final = solve(cole_hopf_wave(x, 0.0, **WAVE), WAVE["nu"], END_TIME / steps, steps)[-1]
    return float(np.max(np.abs(final - cole_hopf_wave(x, END_TIME, **WAVE))))


def orders(errors):
    """Observed orders between runs whose step halves each time."""
    return [float(np.log2(a / b)) for a, b in zip(errors, errors[1:])]


def general_error(points, steps, end_time, samples=64):
    """Maximum-norm error against quadrature, at evenly spaced grid points."""
    x = grid(points)
    k = np.arange(1, 4)[:, np.newaxis]
    a, b = (np.array(GENERAL[name])[:, np.newaxis] for name in ("sines", "cosines"))
    u0 = np.sum(a * np.sin(k * x) + b * np.cos(k * x), axis=0)
    final = solve(u0, GENERAL["nu"], end_time / steps, steps)[-1]
    chosen = slice(None, None, points // samples)
    exact = cole_hopf_quadrature(x[chosen], end_time, **GENERAL)
    return float(np.max(np.abs(final[chosen] - exact)))


def convergence_study():
    """Errors of both cases under refinement in space and in time."""
    cases = {
        "wave": {
            "label": f"Exact wave, nu = {WAVE['nu']}",
            "end_time": END_TIME,
            "error": wave_error,
            "space": ([32, 64, 128, 256, 512], 4000),
            "time": (256, [75, 150, 300, 600]),
        },
        "general": {
            "label": f"General field, nu = {GENERAL['nu']}",
            "end_time": 2.0,
            "error": lambda n, steps: general_error(n, steps, 2.0),
            "space": ([128, 256, 512, 1024, 2048], 16000),
            # Smaller steps would reach the spatial error at this resolution and
            # no longer measure the time order.
            "time": (2048, [800, 1600, 3200]),
        },
    }
    study = {}
    for name, case in cases.items():
        sizes, fixed_steps = case["space"]
        fixed_points, steps = case["time"]
        time_errors = [case["error"](fixed_points, s) for s in steps]
        study[name] = {
            "label": case["label"],
            "end_time": case["end_time"],
            "norm": "maximum",
            "space": {
                "points": sizes,
                "dt": case["end_time"] / fixed_steps,
                "errors": [case["error"](n, fixed_steps) for n in sizes],
            },
            "time": {
                "points": fixed_points,
                "dt": [case["end_time"] / s for s in steps],
                "errors": time_errors,
                "orders": orders(time_errors),
            },
        }
    return study
