import json
from dataclasses import asdict, replace

import numpy as np
import pytest

from rom_benchmark import fno_search
from rom_benchmark.datasets import SAVES
from rom_benchmark.evaluation import LAST
from rom_benchmark.fno_search import (
    Trials, choose, first_round, load_data, search, second_round, third_round,
)  # fmt: skip
from rom_benchmark.training import GRID, Config
from rom_benchmark.tuning import BUDGET

PUBLISHED = Config(4, 4, 2, 1e-2, 1)
BASE = replace(PUBLISHED, conserve_mean=True)


def scores(**changed):
    """First round in which every score is 1, apart from those named like energy_weight_10."""
    values = []
    for config in first_round(PUBLISHED):
        names = [n for n in fno_search.CHANGES if getattr(config, n) != getattr(BASE, n)]
        key = f"{names[0]}_{getattr(config, names[0]):g}" if names else "base"
        values.append((config, changed.pop(key, 1.0)))
    assert not changed
    return values


def test_first_round_changes_one_thing_at_a_time():
    configs = first_round(PUBLISHED)
    assert len(set(configs)) == 8
    assert configs[0] == BASE
    for config in configs[1:]:
        assert config.conserve_mean
        assert sum(a != b for a, b in zip(asdict(config).values(), asdict(BASE).values())) == 1


def test_second_round_combines_the_best_values():
    first = scores(saves_per_call_4=0.9, energy_weight_10=0.8, calls_per_example_2=1.1,
                   calls_per_example_4=1.15)  # fmt: skip
    best = {"saves_per_call": 4, "energy_weight": 10.0, "calls_per_example": 2}
    pairs = [{k: v for k, v in best.items() if k != left_out} for left_out in reversed(best)]
    assert second_round(first) == [replace(BASE, **changes) for changes in (*pairs, best)]


def test_second_round_leaves_out_what_is_clearly_worse():
    first = scores(calls_per_example_2=1.3, calls_per_example_4=np.inf, energy_weight_10=1.1)
    (only,) = second_round(first)
    assert only == replace(BASE, saves_per_call=2, energy_weight=1.0)
    broken = scores(saves_per_call_2=2, saves_per_call_4=2, saves_per_call_8=2,
                    calls_per_example_2=2, calls_per_example_4=2)  # fmt: skip
    assert second_round(broken) == []


def test_third_round_takes_ties_and_always_the_published_configuration():
    configs = first_round(PUBLISHED)
    scored = list(zip(configs, [1.0, 1.1, 1.21, 1.19, 1.05, 1.15, 1.18, 1.12]))
    third = third_round(PUBLISHED, [*scored, (PUBLISHED, 5.0)])
    # 1.21 is no tie. Seven are, but only the best five have a place.
    assert third == [PUBLISHED, *(configs[i] for i in (0, 4, 1, 7, 5))]


def test_choice_needs_a_tie_on_all_viscosities_and_the_lowest_low_score():
    a, b, c = first_round(PUBLISHED)[:3]
    scored = [(a, 1.0), (b, 1.1), (c, 1.3), (PUBLISHED, 1.15)]
    assert choose(scored, [(a, 3.0), (b, 2.0), (c, 1.0), (PUBLISHED, 2.5)]) == b
    # No change needs to win.
    assert choose(scored, [(a, 3.0), (b, 2.0), (PUBLISHED, 1.0)]) == PUBLISHED
    assert choose(scored, [(b, np.inf), (a, np.inf)]) == a


@pytest.fixture
def data(monkeypatch):
    nu = {"train": np.array([0.02, 0.03, 0.05, 0.09]), "validation": np.array([0.035, 0.07])}
    x = np.arange(2 * GRID) * np.pi / GRID
    t = np.arange(SAVES + 1)[:, np.newaxis]
    opened = []

    def load(name):
        opened.append(name)
        u = np.array([np.exp(-n * t / 10) * np.sin(x + 9 * n) for n in nu[name]])
        # Any use of a later time would end in broken numbers.
        u[:, LAST + 1 :] = np.nan
        return u, nu[name]

    monkeypatch.setattr(fno_search, "load_split", load)
    result = load_data()
    assert opened == ["train", "validation"]
    return result


def test_the_check_at_low_viscosity_scores_only_runs_it_did_not_fit(data):
    fitted, scored = data["low"]
    assert fitted[1].tolist() == [0.05, 0.09]
    assert scored[1].tolist() == [0.035, 0.02, 0.03]
    assert np.array_equal(scored[0][1:], data["all"][0][0][:2])
    assert np.array_equal(scored[0][:1], data["all"][1][0][:1])


def test_a_stopped_search_continues_and_gives_the_same_result(data, tmp_path, monkeypatch):
    first = search(PUBLISHED, 1.0, Trials(data, tmp_path, "cpu"), rounds=1)
    assert first["chosen"] is None and len(first["trials"]) == 8
    trained = []
    original = fno_search.train_seeds
    monkeypatch.setattr(
        fno_search, "train_seeds", lambda *a: trained.append(a[0]) or original(*a)
    )
    # A published score far below the others leaves only that configuration.
    full = search(PUBLISHED, 1e-9, Trials(data, tmp_path, "cpu"))
    assert full["trials"][:8] == json.loads(json.dumps(first["trials"]))
    assert len(trained) == len(full["trials"]) - 8
    assert full["trials"][-1]["data"] == "low"
    assert full["chosen"] == asdict(PUBLISHED)
    json.dumps(full, allow_nan=False)
    other = Trials(data, tmp_path, "cpu")
    with pytest.raises(ValueError, match="another trial"):
        other.run(PUBLISHED)


def test_the_budget_is_enforced(data, tmp_path):
    trials = Trials(data, tmp_path, "cpu")
    trials.records = [{"data": "all", "config": None}] * BUDGET
    with pytest.raises(RuntimeError, match="budget"):
        trials.run(PUBLISHED)


def test_the_rounds_fit_into_the_budget():
    largest = len(first_round(PUBLISHED)) + len(second_round(scores())) + 1 + fno_search.FINALISTS
    assert largest == 18 <= BUDGET
