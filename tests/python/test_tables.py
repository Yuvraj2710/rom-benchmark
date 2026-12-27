import pytest

from rom_benchmark.comparison import comparison_page
from rom_benchmark.failure_tables import failures_page
from rom_benchmark.results import REPO
from rom_benchmark.tables import (
    FNO_POINTS, SPLITS, _seeds_cell, coarse_page, cost_page, cost_summary, dominating, fno_page, fno_results_page, fno_tuning_table,
    linear_results_page, operations_page, replace_block,
)  # fmt: skip
from rom_benchmark.training import GRID


@pytest.mark.parametrize(
    "name, fill",
    [
        ("linear_results.md", linear_results_page),
        ("fno.md", fno_page),
        ("fno_results.md", fno_results_page),
        ("cost.md", cost_page),
        ("coarse_solver.md", coarse_page),
        ("operations.md", operations_page),
        ("comparison.md", comparison_page),
        ("failures.md", failures_page),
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


def test_break_even_counts_training_data_and_is_absent_when_never_faster():
    def data(online):
        def time(seconds):
            return {"median": seconds}

        by_rank = [{"rank": 5, "assembly": time(1.0), "online": time(online)}]
        return {
            "chosen": {"pod_galerkin": {"rank": 5}},
            "full": {"online": time(2.0)},
            "pod_galerkin": {"svd": time(3.0), "by_rank": by_rank},
            "fno": {"online": time(1.0)},
            "dmd": {"fit": time(0.1), "online": time(0.1)},
            "training_runs": {"count": 10, "end_time": 2.0},
        }

    # Ten runs to T cost 10 s. With SVD and assembly 14 s, saving 1.5 s per run.
    summary = cost_summary(data(0.5))
    assert summary["generation"] == 10
    assert summary["speedup"] == 4
    assert summary["break_even"] == 10
    assert cost_summary(data(2.5))["break_even"] is None


def test_dominating_needs_every_median_and_maximum_to_be_lower():
    windows = ("[0, T]", "(T, 2T]")

    def errors(median, largest):
        return {w: {"median": median, "max": largest} for w in windows}

    def entry(points, median, largest):
        splits = {s: {"relative_l2": errors(median, largest)} for s in SPLITS}
        return {"config": {"points": points, "steps_per_save": 1}, "splits": splits}

    reference = {s: {"windows": {"relative_l2": errors(0.1, 0.5)}} for s in SPLITS}
    entries = [entry(64, 0.01, 0.6), entry(256, 0.01, 0.1), entry(128, 0.05, 0.4)]
    assert dominating(entries, reference) == entries[2]


def test_the_tables_count_the_fno_on_its_own_grid():
    assert FNO_POINTS == GRID
