from copy import deepcopy

import pytest

from rom_benchmark.local_tables import _wins, error_table, search_table
from rom_benchmark.results import REPO, read_results
from rom_benchmark.retest import NEW


def data(name):
    return read_results(REPO / f"results/{name}.json")["data"]


def test_a_broken_run_never_wins():
    assert _wins([1.0, None, None, 2.0], [2.0, 1.0, None, 2.0]) == 1


def test_the_search_table_has_one_row_per_model():
    search = data("search_local_bases")
    rows = search_table(search).splitlines()[2:]
    assert len(rows) == 10
    assert rows[0].startswith("| 1 (version 1.0.0) | 81 | 7.6e-05 |")
    assert sum("(chosen)" in row for row in rows) == 1
    assert sum("not measured" not in row for row in rows) == 2


def test_the_published_model_is_measured_as_in_the_retest():
    now, before = data("evaluation_local_bases")["splits"], data("retest")["splits"]
    for split in NEW.values():
        for metric, windows in now[split]["published"]["windows"].items():
            for window, summary in windows.items():
                old = before[split]["pod_galerkin"]["windows"][metric][window]
                # Rounding differs, because the matrix products have other shapes.
                assert summary["median"] == pytest.approx(old["median"], rel=1e-9, abs=1e-12)
                assert summary["max"] == pytest.approx(old["max"], rel=1e-9, abs=1e-12)


def test_counts_of_better_runs_follow_the_errors():
    splits, solvers = deepcopy(data("evaluation_local_bases")["splits"]), data("retest")["splits"]
    for split in splits.values():
        split["chosen"] = deepcopy(split["published"])
    assert all("| 0 of 128 |" in row for row in error_table(splits, solvers).splitlines()[2:])
