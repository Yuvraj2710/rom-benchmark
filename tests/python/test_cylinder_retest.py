from copy import deepcopy

import numpy as np
import pytest

from rom_benchmark.cylinder_data import NEW, NEW_MANIFEST
from rom_benchmark.cylinder_retest import (
    ABOVE, INSIDE, RESULTS, claims, correlation, first_table, median_range, new_table, typical,
)  # fmt: skip
from rom_benchmark.results import read_results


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


@pytest.fixture(scope="module")
def new():
    return new_table(read_results(RESULTS)["data"])


def test_the_new_results_cover_every_new_run(new):
    assert set(read_results(NEW_MANIFEST)["data"]["splits"]) == set(NEW)
    for rows in new.values():
        assert len(rows["FNO"]) == 5
        for method in ("POD-Galerkin", "FNO", "DMD", "Coarse solver", "Projection"):
            for record in rows[method]:
                assert {len(errors) for errors in record["runs"].values()} == {len(rows["reynolds"])} == {64}


def test_the_statements_of_the_page_match_the_results(first, new):
    assert failing(new) == [0]
    before, after = (median_range(t[INSIDE]["POD-Galerkin"], "late") for t in (first, new))
    assert after[0] < typical(first[INSIDE]["POD-Galerkin"], "late") < after[1]
    assert before[0] < typical(new[INSIDE]["POD-Galerkin"], "late") < before[1]
    for results in (first, new):
        for rows in results.values():
            galerkin, fno = (correlation(rows, m, "early", "change") for m in ("POD-Galerkin", "FNO"))
            assert 0 < galerkin < min(fno, correlation(rows, "DMD", "late", "change"))
    strouhal = [np.sort(np.concatenate([r["runs"]["strouhal"] for r in t[INSIDE]["FNO"]])) for t in (first, new)]
    assert strouhal[1][-1] > 10 * strouhal[0][-1] > 10 * strouhal[1][-2]


def test_the_range_of_a_median_is_that_of_drawn_runs():
    same = [{"runs": {"late": [0.5] * 9}}]
    assert median_range(same, "late") == (0.5, 0.5)
    # The median of n normal values varies by about 1.25 / sqrt(n).
    values = np.random.default_rng(0).normal(size=400)
    low, high = median_range([{"runs": {"late": values}}], "late", samples=2000)
    assert low < np.median(values) < high
    assert high - low == pytest.approx(2 * 1.96 * 1.25 / 20, rel=0.35)
