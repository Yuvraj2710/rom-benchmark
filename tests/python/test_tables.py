import pytest

from rom_benchmark.results import REPO
from rom_benchmark.tables import (
    _seeds_cell, fno_page, fno_results_page, fno_tuning_table, linear_results_page, replace_block,
)  # fmt: skip


@pytest.mark.parametrize(
    "name, fill",
    [
        ("linear_results.md", linear_results_page),
        ("fno.md", fno_page),
        ("fno_results.md", fno_results_page),
    ],
)
def test_committed_page_matches_the_results(name, fill):
    text = (REPO / "docs" / name).read_text()
    assert fill(text) == text


def test_tuning_table_sorts_by_score_and_keeps_failures():
    def trial(width, score):
        config = {"width": width, "modes": 8, "layers": 2, "rate": 0.001, "epochs": 5}
        return {"config": config, "score": score}

    trials = [trial(1, None), trial(2, 0.5), trial(3, 0.25)]
    training = [{"parameters": 10 * i, "seconds": 1.0} for i in (1, 2, 3)]
    rows = fno_tuning_table({"fno": {"trials": trials, "training": training}}).splitlines()[2:]
    assert [row.split(" | ")[0] for row in rows] == ["| 3", "| 2", "| 1"]
    assert "| 30 | 2.50e-01 |" in rows[0]
    assert "| 10 | failed |" in rows[2]


def test_block_is_replaced_and_must_exist():
    text = "a\n<!-- begin x -->\nold\n<!-- end x -->\nb"
    assert replace_block(text, "x", "new") == "a\n<!-- begin x -->\nnew\n<!-- end x -->\nb"
    with pytest.raises(ValueError):
        replace_block(text, "y", "new")


def test_seeds_cell_shows_spread_worst_run_and_failures():
    good = [{"median": m, "max": 10 * m, "broken": 0} for m in (0.1, 0.2, 0.3)]
    assert _seeds_cell(good) == "2.0e-01 ± 1e-01 / 3.0e+00"
    bad = {"median": None, "max": None, "broken": 40}
    assert _seeds_cell([*good, bad]) == "infinite / infinite (40 broken)"
