import pytest

from rom_benchmark.correction_tables import (
    PLAIN, error_table, round_one_table, search_table, time_table, use_table, verdict_table,
)  # fmt: skip
from rom_benchmark.learned_correction import PLAIN as SOLVERS
from rom_benchmark.results import REPO, read_results
from rom_benchmark.retest import NEW
from rom_benchmark.tables import COLUMNS


def errors(median):
    summary = {"median": median, "p90": 2 * median, "max": 3 * median, "runs": 4, "broken": 0}
    return {metric: {w: summary for w in ("[0, T]", "(T, 2T]")} for metric in COLUMNS}


@pytest.fixture
def splits():
    """Seeds with a mean of 2 and a standard deviation of 0.1."""
    plain = dict(zip(PLAIN, map(errors, (9.0, 2.3, 2.1, 1.5, 1.0))))
    split = {"plain": plain, "formula": errors(4.0), "learned": [errors(m) for m in (1.9, 2.0, 2.1)]}
    return {name: split for name in NEW.values()}


def costs(**seconds):
    """Three machines on which the named solvers are faster, and two on which they are not."""
    def machine(factor):
        online = {n: {"median": 1e-3 * factor} for n in PLAIN}
        online |= {k[1:]: {"median": 1e-3 * v} for k, v in seconds.items()}
        return {"online": {**online, "learned": {"median": 2e-3}, "formula": {"median": 1.9e-3}}}

    return [machine(1.9)] * 3 + [machine(2.1)] * 2


def test_the_solvers_are_those_of_the_test():
    assert PLAIN == tuple(map(str, SOLVERS))


def test_the_search_tables_hold_every_trial():
    search = read_results(REPO / "results/search_learned_correction.json")["data"]
    rows = search_table(search).splitlines()[2:]
    assert len(round_one_table(search).splitlines()) == 2 + 6
    assert len(rows) == 6 + 6
    assert [("(chosen)" in r, "9.2e-05" in r) for r in rows].count((True, True)) == 1
    assert sum("not measured" in r for r in rows) == 3


def test_a_difference_must_exceed_two_deviations(splits):
    row = verdict_table(splits).splitlines()[2]
    cells = [c.strip() for c in row.strip("|").split("|")][2:]
    assert cells == ["better", "better", "no clear difference", "worse", "worse", "better"]
    assert len(error_table(splits).splitlines()) == 2 + 16


def test_useful_only_without_a_solver_that_is_as_fast_and_as_accurate(splits):
    first = use_table(splits, costs()).splitlines()[2]
    assert "| 144 points, 160 points, 192 points | no |" in first
    # A solver that is slower everywhere, or more accurate but slower, does not count.
    slow = use_table(splits, costs(_144=2.5, _160=2.5, _192=2.5)).splitlines()[2]
    assert "| none | yes |" in slow


def test_the_operations_are_those_of_the_rules(splits):
    rows = time_table(costs(), 15392).splitlines()[2:]
    work = {r.split("|")[1].strip(): float(r.split("|")[-2]) for r in rows}
    assert work["96 points"] < work["Formula"] < work["Learned correction"] < work["192 points"]
    assert "3 of 5" in rows[0] and "5 of 5" in rows[5]
