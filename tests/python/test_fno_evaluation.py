import json

import numpy as np
import pytest

from rom_benchmark import fno_evaluation
from rom_benchmark.benchmark import SEED
from rom_benchmark.burgers import grid
from rom_benchmark.datasets import SAVES
from rom_benchmark.evaluation import LAST
from rom_benchmark.fno_evaluation import SEEDS, evaluate, load_stepper, train_seeds
from rom_benchmark.training import GRID, Config, predict

NU = np.array([0.03, 0.09])


@pytest.fixture(scope="module")
def runs():
    t = np.arange(SAVES + 1)[:, np.newaxis]
    return np.array([np.exp(-n * t / 10) * np.sin(grid(2 * GRID)) for n in NU])


@pytest.fixture(scope="module")
def trained(runs, tmp_path_factory):
    folder = tmp_path_factory.mktemp("weights")
    seen = runs.copy()
    # Training that touched a later time would end in broken weights.
    seen[:, LAST + 1 :] = np.nan
    config = Config(4, 4, 2, 1e-2, 2)
    return train_seeds(config, seen, NU, seeds=(1, 2), folder=folder, device="cpu"), folder


def test_at_least_five_seeds_and_none_from_tuning():
    assert len(set(SEEDS)) == len(SEEDS) >= 5
    assert SEED not in SEEDS


def test_saved_models_differ_by_seed_and_are_finite(runs, trained):
    records, folder = trained
    first, second = (
        predict(load_stepper(r, folder, "cpu"), runs[:, 0], NU, saves=5) for r in records
    )
    assert np.all(np.isfinite(first)) and np.all(np.isfinite(second))
    assert np.max(np.abs(first - second)) > 1e-6


def test_other_weights_than_recorded_are_refused(trained):
    records, folder = trained
    with pytest.raises(ValueError, match="recorded"):
        load_stepper({**records[0], "sha256": records[1]["sha256"]}, folder, "cpu")


def test_evaluation_reports_every_seed(runs, trained, monkeypatch):
    monkeypatch.setattr(fno_evaluation, "load_split", lambda name: (runs, NU))
    records, folder = trained
    result = evaluate(records, folder, "cpu")
    assert result["seeds"] == [1, 2]
    for split in result["splits"].values():
        medians = [m["windows"]["relative_l2"]["(T, 2T]"]["median"] for m in split["fno"]]
        assert len(set(medians)) == 2
        assert split["grid"]["(T, 2T]"]["max"] < 1e-12
    json.dumps([records, result], allow_nan=False)


def test_a_model_with_several_times_per_call_is_restored(runs, tmp_path):
    config = Config(4, 4, 2, 1e-2, 1, saves_per_call=3)
    (record,) = train_seeds(config, runs, NU, seeds=(1,), folder=tmp_path, device="cpu")
    # A record read from a file, as in the evaluation.
    stepper = load_stepper(json.loads(json.dumps(record)), tmp_path, "cpu")
    assert predict(stepper, runs[:, 0], NU, saves=5).shape == runs[:, :6].shape
    assert stepper.scale.shape == (3,)
