import json

import numpy as np
import pytest

from rom_benchmark import training_size
from rom_benchmark.burgers import grid
from rom_benchmark.datasets import SAVES
from rom_benchmark.evaluation import LAST
from rom_benchmark.fno_evaluation import train_seeds
from rom_benchmark.training import GRID, Config
from rom_benchmark.training_size import DRAWS, SIZES, same_steps, study, subset, train_part

CONFIG = Config(4, 4, 2, 1e-2, 1)
NU = np.linspace(0.02, 0.1, 256)


@pytest.fixture(scope="module")
def fields():
    t = np.arange(SAVES + 1)[:, np.newaxis]
    waves = [np.exp(-n * t / 10) * np.sin(grid(2 * GRID) + n) for n in NU[::32]]
    u = np.array(waves)
    # Any use of a later time would end in broken numbers.
    u[:, LAST + 1 :] = np.nan
    return u, NU[::32]


@pytest.mark.parametrize("count", SIZES)
def test_subsets_cover_the_viscosity_range_and_depend_on_the_draw(count):
    shuffled = np.random.default_rng(1).permutation(NU)
    picks = [subset(shuffled, count, draw) for draw in DRAWS]
    for runs in picks:
        assert len(set(runs.tolist())) == count
        # One run from every group of neighbouring viscosities.
        groups = np.searchsorted(NU, shuffled[runs]) // (len(NU) // count)
        assert sorted(groups.tolist()) == list(range(count))
    assert not np.array_equal(picks[0], picks[1])
    assert np.array_equal(picks[0], subset(shuffled, count, DRAWS[0]))


def test_uneven_groups_are_refused():
    with pytest.raises(ValueError, match="equal groups"):
        subset(NU, 100, 1)


def test_every_size_takes_the_same_number_of_steps():
    config = Config(48, 32, 5, 1e-3, 100)
    # Batches per epoch, rounded up as in the training.
    steps = {same_steps(config, n, 256).epochs * -(-n * LAST // 64) for n in (*SIZES, 256)}
    assert steps == {40000}


def test_finished_trainings_are_reused_and_others_refused(fields, tmp_path, monkeypatch):
    u, nu = fields
    first = train_part(CONFIG, u, nu, 4, 1, tmp_path, "cpu")
    monkeypatch.setattr(training_size, "train_seeds", None)
    assert train_part(CONFIG, u, nu, 4, 1, tmp_path, "cpu") == json.loads(json.dumps(first))
    with pytest.raises(ValueError, match="another training"):
        train_part(Config(4, 4, 2, 2e-2, 1), u, nu, 4, 1, tmp_path, "cpu")


def test_study_reports_every_size_and_draw(fields, tmp_path, monkeypatch):
    u, nu = fields
    opened = []
    monkeypatch.setattr(training_size, "load_split", lambda name: opened.append(name) or fields)
    full = train_seeds(CONFIG, u, nu, DRAWS, tmp_path / "full", "cpu")
    chosen = {"pod_galerkin": {"rank": 2, "damping": 0.0}, "fno": vars(CONFIG)}
    result = study(chosen, full, tmp_path, tmp_path / "full", (4,), "cpu")
    assert opened == ["train", "validation"]
    assert {n: len(e["fno"]) for n, e in result["errors"].items()} == {4: 3, 8: 3}
    assert {n: len(e["linear"]) for n, e in result["errors"].items()} == {4: 3, 8: 1}
    # The waves span two modes, which every subset contains.
    assert result["errors"][4]["linear"][0]["projection"]["max"] < 1e-10
    json.dumps(result, allow_nan=False)
