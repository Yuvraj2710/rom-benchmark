import json

import numpy as np
import pytest

from rom_benchmark.tuning import BUDGET, Search, score


def test_score_is_the_median_run_of_the_mean_in_time():
    reference = np.ones((3, 2, 4))
    # Run i is off by a constant factor, so its relative error is that factor.
    factors = np.array([[0.1, 0.3], [0.0, 0.0], [5.0, 5.0]])
    assert score(reference * (1 + factors[..., np.newaxis]), reference) == pytest.approx(0.2)


def test_score_is_infinite_when_most_runs_break():
    reference = np.ones((3, 2, 4))
    predicted = reference.copy()
    predicted[0, 1, 0] = np.nan
    assert np.isfinite(score(predicted, reference))
    predicted[1, 1, 0] = np.nan
    assert score(predicted, reference) == np.inf


def test_search_picks_the_lowest_score_and_records_failures():
    scores = {1: 0.5, 2: np.inf, 3: 0.2, 4: 0.2}
    search = Search("demo", lambda config: scores[config["rank"]])
    for rank in scores:
        search.run({"rank": rank})
    record = search.record()
    assert record["chosen"] == {"rank": 3}
    assert [trial["score"] for trial in record["trials"]] == [0.5, None, 0.2, 0.2]
    json.dumps(record, allow_nan=False)


def test_budget_cannot_be_exceeded_or_spent_twice():
    search = Search("demo", lambda config: 1.0)
    search.run({"rank": 0})
    with pytest.raises(ValueError, match="already tried"):
        search.run({"rank": 0})
    for rank in range(1, BUDGET):
        search.run({"rank": rank})
    with pytest.raises(RuntimeError, match="budget"):
        search.run({"rank": BUDGET})


def test_all_failures_leave_nothing_to_choose():
    search = Search("demo", lambda config: np.inf)
    search.run({"rank": 1})
    with pytest.raises(RuntimeError, match="failed"):
        search.best()
