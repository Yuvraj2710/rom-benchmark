from copy import deepcopy

import numpy as np
import pytest

from rom_benchmark.cylinder_retest import ABOVE, INSIDE, claims, correlation, first_table


@pytest.fixture(scope="module")
def first():
    return first_table()


@pytest.fixture
def results(first):
    return deepcopy(first)


def failing(results):
    return [i for i, holds in enumerate(claims(results).values()) if not holds]


def test_every_claim_holds_on_the_runs_it_was_made_for(results):
    assert failing(results) == []


@pytest.mark.parametrize(
    "claim, split, method, metric, key, value",
    [
        (1, ABOVE, "Coarse solver", "lift", "max", 5.0),
        (2, INSIDE, "FNO", "late", "median", 0.052),
        (3, INSIDE, "FNO", "drag", "median", 0.001),
        (5, ABOVE, "FNO", "late", "median", 1.01),
        (6, ABOVE, "FNO", "strouhal", "median", 0.04),
        (7, ABOVE, "Projection", "early", "median", 0.05),
        (8, INSIDE, "DMD", "late", "median", 0.045),
        (9, INSIDE, "POD-Galerkin", "late", "broken", 1),
    ],
)
def test_a_claim_fails_when_its_numbers_change(results, claim, split, method, metric, key, value):
    for record in results[split][method]:
        record["errors"][metric][key] = value
    assert claim in failing(results)


def test_large_errors_inside_break_the_first_claim_and_the_factor_of_ten(results):
    for record in results[INSIDE]["FNO"]:
        record["errors"]["late"]["median"] = 0.06
    assert {0, 4} <= set(failing(results))


def test_one_seed_with_its_worst_lift_elsewhere_is_enough(results):
    results[INSIDE]["FNO"][2]["runs"]["lift"][-1] = 3.0
    assert failing(results) == [10]


def test_claims_about_the_start_follow_the_runs(results):
    rows = results[INSIDE]
    change = rows["change"]
    for record in [*rows["FNO"], *rows["DMD"]]:
        record["runs"]["early"] = record["runs"]["late"] = (1 / change).tolist()
    assert correlation(rows, "DMD", "late", "change") == pytest.approx(-1.0)
    assert failing(results) == [11, 12]


def test_a_broken_run_counts_as_the_largest_error(results):
    rows = results[INSIDE]
    errors = np.sort(rows["change"])
    record = rows["DMD"][0]
    record["runs"]["late"] = [None if c == errors[-1] else float(c) for c in rows["change"]]
    assert correlation(rows, "DMD", "late", "change") == pytest.approx(1.0)
