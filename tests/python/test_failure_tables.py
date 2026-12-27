import numpy as np
import pytest

from rom_benchmark.failure_tables import errors_of, rank_correlation, steepness_table
from rom_benchmark.results import REPO, read_results


def test_rank_correlation_depends_on_order_only():
    x = np.array([1.0, 2.0, 5.0, 9.0])
    assert rank_correlation(x, np.exp(x)) == pytest.approx(1)
    assert rank_correlation(x, -x) == pytest.approx(-1)


def test_every_run_is_counted_in_one_slope_group():
    def split(slopes, errors):
        return {"steepest": {"[0, T]": slopes}, "errors": {"fno": [{"[0, T]": errors}]}}

    study = {"splits": {
        "test_interpolation": split([1.0, 4.0, 5.0], [0.1, 0.3, 0.5]),
        "test_extrapolation": split([30.0], [0.9]),
    }}  # fmt: skip
    rows = steepness_table(study).splitlines()[2:]
    assert rows[0] == "| 0 to 4 | 2.0e-01 (2 runs) | no runs |"
    assert rows[-1] == "| 20 to 40 | no runs | 9.0e-01 (1 runs) |"


@pytest.mark.parametrize("split", ["test_interpolation", "test_extrapolation"])
@pytest.mark.parametrize("window", ["[0, T]", "(T, 2T]"])
def test_the_analysed_predictions_are_the_reported_ones(split, window):
    def data(name):
        return read_results(REPO / f"results/{name}.json")["data"]["splits"][split]

    study, linear, fno = (data(n) for n in ("failure_analysis", "evaluation_linear", "evaluation_fno"))
    # The GPU need not repeat a prediction to the last bit.
    for method in ("pod_galerkin", "dmd"):
        reported = linear[method]["windows"]["relative_l2"][window]["max"]
        assert max(errors_of(study, method, window)) == pytest.approx(reported, rel=1e-6)
    for seed, measured in zip(study["errors"]["fno"], fno["fno"], strict=True):
        reported = measured["windows"]["relative_l2"][window]["max"]
        assert max(seed[window]) == pytest.approx(reported, rel=1e-3)
