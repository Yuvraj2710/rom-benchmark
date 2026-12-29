import json

import numpy as np
import pytest
import torch

from rom_benchmark import correction_final as final
from rom_benchmark import learned_correction as lc
from rom_benchmark.burgers import grid, solve
from rom_benchmark.correction_final import SEEDS, chosen, evaluate_once, load_correction, train_all
from rom_benchmark.datasets import SAVES
from rom_benchmark.fno_evaluation import SEEDS as PUBLISHED_SEEDS
from rom_benchmark.improved_fno import SEEDS as IMPROVED_SEEDS
from rom_benchmark.learned_correction import KEPT, PLAIN, TOTAL, Config
from rom_benchmark.results import read_results
from rom_benchmark.retest import NEW

CONFIG = Config("product", True, 1)
NU = np.array([0.03, 0.06, 0.1])


@pytest.fixture(scope="module")
def runs():
    x = grid(256)
    fields = [np.sin(x) + 0.5 * np.cos(2 * x + 1), np.sin(2 * x), 0.7 * np.cos(x) - 0.4 * np.sin(3 * x)]
    return np.array([solve(f, nu, 0.005, 4, SAVES) for f, nu in zip(fields, NU)])


@pytest.fixture
def trained(runs, monkeypatch, tmp_path):
    monkeypatch.setattr(lc, "IN_SOLVER", {"steps": 20, "batch": 4})
    monkeypatch.setattr(final, "load_data", lambda: {"all": ((runs, NU), None)})
    threads = torch.get_num_threads()
    yield train_all(CONFIG, map, seeds=(1, 2), folder=tmp_path / "weights")
    torch.set_num_threads(threads)


def test_seeds_are_new():
    assert SEEDS == (2037, 2038, 2039, 2040, 2041)
    assert not {*SEEDS} & {*PUBLISHED_SEEDS, *IMPROVED_SEEDS}


def test_a_stopped_search_leaves_nothing_to_train():
    with pytest.raises(ValueError, match="no correction"):
        chosen({"chosen": None})


def test_finished_trainings_are_read_again(trained, monkeypatch, tmp_path):
    monkeypatch.setattr(final, "load_data", None)
    again = train_all(CONFIG, map, seeds=(1, 2), folder=tmp_path / "weights")
    assert again == json.loads(json.dumps(trained))
    with pytest.raises(ValueError, match="another training"):
        train_all(Config("product", False, 1), map, seeds=(1,), folder=tmp_path / "weights")


def test_the_timing_gets_the_filters_of_the_first_seed(trained):
    assert trained["timing"]["seed"] == 1
    assert len(trained["timing"]["filters"]) == 2 * (2 * KEPT + TOTAL)


def test_other_weights_are_refused(trained, tmp_path):
    folder, run = tmp_path / "weights", trained["runs"][0]
    load_correction(run, folder)
    (folder / "seed_1.pt").write_bytes((folder / "seed_2.pt").read_bytes())
    with pytest.raises(ValueError, match="not the file"):
        load_correction(run, folder)


def test_the_new_splits_are_used_only_once(runs, trained, monkeypatch, tmp_path):
    asked = []
    monkeypatch.setattr(final, "load_split", lambda name: asked.append(name) or (runs, NU))
    path = tmp_path / "evaluation.json"
    evaluate_once(trained["runs"], path, tmp_path / "weights")
    assert asked == list(NEW.values())
    data = read_results(path)["data"]
    assert data["weights"] == [run["sha256"] for run in trained["runs"]]
    for split in data["splits"].values():
        assert len(split["learned"]) == 2 and set(split["plain"]) == {str(n) for n in PLAIN}
        for errors in (*split["learned"], split["formula"], *split["plain"].values()):
            assert errors["relative_l2"]["[0, T]"]["runs"] == 3
    with pytest.raises(FileExistsError, match="only once"):
        evaluate_once(trained["runs"], path, tmp_path / "weights")
