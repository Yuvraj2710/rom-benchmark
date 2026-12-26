"""Errors of a predicted run against the reference, one value per saved time.

Fields have shape (..., points) on the periodic domain [0, 2 pi). A prediction
that is not finite gets an infinite error, so a failed run can never look good
or drop out of a statistic unnoticed. docs/metrics.md explains each choice.
"""

import numpy as np

# Half-width of the window around the true front in which the predicted front
# is searched. Position errors cannot exceed it.
FRONT_WINDOW = np.pi / 8


def derivative(u):
    modes = np.arange(u.shape[-1] // 2 + 1)
    factor = 1j * modes
    # The derivative of the highest mode vanishes at every grid point.
    factor[-1] = 0
    return np.fft.irfft(factor * np.fft.rfft(u), axis=-1, n=u.shape[-1])


def _infinite_where_broken(error, predicted):
    return np.where(np.all(np.isfinite(predicted), axis=-1), error, np.inf)


def _finite(predicted):
    """Zeros in place of broken fields, whose errors are overwritten later."""
    broken = ~np.all(np.isfinite(predicted), axis=-1, keepdims=True)
    return np.where(broken, 0.0, predicted)


def relative_l2(predicted, reference):
    """Norm of the error over the norm of the reference at the same time."""
    error = np.linalg.norm(_finite(predicted) - reference, axis=-1)
    return _infinite_where_broken(error / np.linalg.norm(reference, axis=-1), predicted)


def energy_error(predicted, reference):
    """Relative error of the energy. Negative means too little energy."""
    ratio = np.sum(_finite(predicted) ** 2, axis=-1) / np.sum(reference**2, axis=-1)
    return _infinite_where_broken(ratio - 1, predicted)


def gradient_error(predicted, reference):
    """Relative error of the largest slope. Negative means a front too smooth."""
    largest = [np.max(np.abs(derivative(u)), axis=-1) for u in (_finite(predicted), reference)]
    return _infinite_where_broken(largest[0] / largest[1] - 1, predicted)


def _refine(slope, index):
    """Offset, in grid spacings, of the minimum of a parabola through 3 points."""
    n = slope.shape[-1]
    left, middle, right = (
        np.take_along_axis(slope, ((index + shift) % n)[..., np.newaxis], axis=-1)[..., 0]
        for shift in (-1, 0, 1)
    )
    curvature = left - 2 * middle + right
    # At the edge of the search window the point need not be a local minimum.
    # Then the grid point itself is the answer.
    is_minimum = (middle <= left) & (middle <= right) & (curvature > 0)
    return np.where(is_minimum, (left - right) / (2 * np.where(is_minimum, curvature, 1)), 0.0)


def front_position_error(predicted, reference):
    """Distance between the steepest descents of prediction and reference.

    A run can hold several shocks of similar strength. The search is limited to
    a window around the true front, so that choosing another shock does not
    count as a displacement.
    """
    n = reference.shape[-1]
    spacing = 2 * np.pi / n
    true_slope, slope = derivative(reference), derivative(_finite(predicted))
    centre = np.argmin(true_slope, axis=-1)
    offsets = np.arange(-round(FRONT_WINDOW / spacing), round(FRONT_WINDOW / spacing) + 1)
    window = (centre[..., np.newaxis] + offsets) % n
    best = np.argmin(np.take_along_axis(slope, window, axis=-1), axis=-1)
    found = offsets[best] + _refine(slope, (centre + offsets[best]) % n)
    distance = spacing * np.abs(found - _refine(true_slope, centre))
    return _infinite_where_broken(np.minimum(distance, FRONT_WINDOW), predicted)


def summarize(errors):
    """Median, 90th percentile and maximum over runs, and the number that broke.

    Percentiles are actual runs, not interpolated values, so they stay defined
    when some runs are infinite. An infinite statistic is written as None.
    """
    errors = np.abs(np.asarray(errors, dtype=float))
    if np.any(np.isnan(errors)):
        raise ValueError("errors must not be NaN")
    values = np.quantile(errors, [0.5, 0.9, 1.0], method="higher")
    keys = ("median", "p90", "max")
    summary = {k: float(v) if np.isfinite(v) else None for k, v in zip(keys, values)}
    return {**summary, "runs": errors.size, "broken": int(np.sum(np.isinf(errors)))}
