from dataclasses import asdict

import numpy as np
import pytest

from rom_benchmark import fno_evaluation, fno_search
from rom_benchmark.burgers import grid
from rom_benchmark.datasets import SAVES
from rom_benchmark.evaluation import LAST
from rom_benchmark.improved_fno import (
    SEEDS, chosen, compare, measure_once, train_all, verdict,
)  # fmt: skip
from rom_benchmark.results import REPO, read_results
from rom_benchmark.retest import NEW
from rom_benchmark.training import GRID, Config

NU = np.array([0.03, 0.09])
CONFIG = asdict(Config(4, 4, 2, 1e-2, 1, conserve_mean=True))


@pytest.fixture(scope="module")
def fields():
    t = np.arange(SAVES + 1)[:, np.newaxis]
    return np.array([np.exp(-n * t / 10) * np.sin(grid(2 * GRID)) for n in NU])


def row(*medians):
    return {"runs": [{"energy": {"median": m}} for m in medians]}


def test_the_seeds_are_new():
    assert len(set(SEEDS)) == 5
    assert not set(SEEDS) & {fno_search.SEED, *fno_evaluation.SEEDS}


def test_only_a_finished_search_with_a_new_winner_is_trained():
    assert chosen({"chosen": {"width": 2}, "published": {"width": 1}}) == {"width": 2}
    with pytest.raises(ValueError, match="not finished"):
        chosen({"chosen": None, "published": {"width": 1}})
    with pytest.raises(ValueError, match="nothing to train"):
        chosen({"chosen": {"width": 1}, "published": {"width": 1}})


def test_the_recorded_choice_follows_from_the_recorded_scores():
    data = read_results(REPO / "results/search_fno.json")["data"]
    scored = {"all": [(Config(**data["published"]), data["published_score"])], "low": []}
    for trial in data["trials"]:
        scored[trial["data"]].append((Config(**trial["config"]), trial["score"]))
    assert asdict(fno_search.choose(scored["all"], scored["low"])) == chosen(data)


def test_a_verdict_needs_more_than_two_standard_deviations():
    old = row(0.9, 1.0, 1.1)  # standard deviation 0.1
    assert verdict(old, row(0.75, 0.75), "energy") == "better"
    assert verdict(old, row(0.85, 0.85), "energy") == "no clear difference"
    assert verdict(old, row(1.25, 1.25), "energy") == "worse"
    # The larger spread counts, also if it is that of the new model.
    assert verdict(row(1.0, 1.0), row(0.5, 0.9), "energy") == "no clear difference"


def test_a_broken_model_is_never_better():
    assert verdict(row(1.0, 1.1), row(0.5, None), "energy") == "worse"
    assert verdict(row(None), row(None), "energy") == "no clear difference"


def test_trainings_are_kept_and_measured_once(fields, tmp_path, monkeypatch):
    seen = fields.copy()
    # Training that touched a later time would end in broken weights.
    seen[:, LAST + 1 :] = np.nan
    runs = train_all(CONFIG, seen, NU, (1, 2), tmp_path, "cpu")
    assert [r["seed"] for r in runs] == [1, 2]
    asked = []
    monkeypatch.setattr(fno_evaluation, "load_split", lambda n: asked.append(n) or (fields, NU))
    path = tmp_path / "evaluation.json"
    measure_once(runs, path, tmp_path, "cpu")
    assert asked == list(NEW.values())
    splits = read_results(path)["data"]["splits"]
    table = compare(splits, splits)
    assert {v for cells in table.values() for *_, v in cells.values()} == {"no clear difference"}
    with pytest.raises(FileExistsError, match="only once"):
        measure_once(runs, path, tmp_path, "cpu")
    # A second start must neither train again nor accept another configuration.
    monkeypatch.setattr(fno_evaluation, "train_seeds", None)
    assert train_all(CONFIG, seen, NU, (1, 2), tmp_path, "cpu") == runs
    with pytest.raises(ValueError, match="another training"):
        train_all({**CONFIG, "width": 6}, seen, NU, (1, 2), tmp_path, "cpu")
