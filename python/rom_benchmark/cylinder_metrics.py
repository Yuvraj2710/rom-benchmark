"""Errors of a predicted cylinder flow. docs/cylinder_metrics.md explains each choice.

A prediction that is not finite gets an infinite error, and so does a wake that
no longer sheds, so neither can drop out of a statistic unnoticed.
"""

import numpy as np

from rom_benchmark.cylinder import cycles

BROKEN = {"early": np.inf, "late": np.inf, "strouhal": np.inf, "drag": np.inf, "lift": np.inf}


def late_part(count):
    """The second half of a run, without its middle: (T, 2T] of a run over [0, 2T]."""
    return slice(count // 2 + 1, None)


def fluctuation(flow, reference):
    """Root mean square norm of the velocity fluctuations in the second half."""
    late = reference[late_part(len(reference))]
    return np.sqrt(np.mean(flow.norm(late - late.mean(axis=0)) ** 2))


def velocity_error(flow, predicted, reference):
    """Norm of the velocity error at every time over that of the fluctuations."""
    finite = np.all(np.isfinite(predicted), axis=(-2, -1))
    error = np.full(len(reference), np.inf)
    error[finite] = flow.norm(predicted[finite] - reference[finite])
    return error / fluctuation(flow, reference)


def statistics(times, drag, lift):
    """Strouhal number, mean drag and lift amplitude over whole periods.

    None if there are fewer than two periods.
    """
    passes = cycles(times, lift)
    if len(passes) < 3:
        return None
    whole = (times >= passes[0]) & (times < passes[-1])
    return {
        "strouhal": (len(passes) - 1) / (passes[-1] - passes[0]),
        "drag": np.mean(drag[whole]),
        # Of a sine wave. The largest sample would depend on where the samples fall.
        "lift": np.sqrt(2 * np.mean((lift[whole] - np.mean(lift[whole])) ** 2)),
    }


def run_errors(flow, times, predicted, reference, reynolds):
    """Mean velocity error on (0, T] and (T, 2T], and relative errors of the shedding."""
    late = late_part(len(times))
    error = velocity_error(flow, predicted, reference)
    result = {**BROKEN, "early": np.mean(error[1 : late.start]), "late": np.mean(error[late])}
    if not np.all(np.isfinite(error)):
        return error, result
    found, true = (
        statistics(times[late], *(f[late] for f in flow.forces(modes, reynolds)))
        for modes in (predicted, reference)
    )
    if found is not None:
        result |= {key: abs(found[key] / true[key] - 1) for key in true}
    return error, result
