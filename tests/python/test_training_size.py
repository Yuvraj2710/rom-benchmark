import json

import numpy as np
import pytest

from rom_benchmark import training_size
from rom_benchmark.burgers import grid
from rom_benchmark.datasets import SAVES
from rom_benchmark.evaluation import LAST
from rom_benchmark.fno_evaluation import train_seeds
from rom_benchmark.results import REPO, read_results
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


@pytest.fixture(scope="module")
def results():
    return read_results(REPO / "results/training_size.json")["data"]


def medians(results, method):
    """Medians of every draw, smallest size first."""
    ordered = [results["errors"][size] for size in sorted(results["errors"], key=int)]
    if method == "fno":
        return [[e["median"] for e in errors["fno"]] for errors in ordered]
    return [[e[method]["median"] for e in errors["linear"]] for errors in ordered]


def test_statements_about_the_fno_hold(results):
    fno = medians(results, "fno")
    assert all(max(more) < min(fewer) for fewer, more in zip(fno, fno[1:]))
    assert 9 < np.mean(fno[0]) / np.mean(fno[-1]) < 13
    gains = [np.mean(fewer) / np.mean(more) for fewer, more in zip(fno, fno[1:])]
    assert min(gains) == gains[-1]


def test_statements_about_pod_galerkin_hold(results):
    galerkin, projection = medians(results, "pod_galerkin"), medians(results, "projection")
    means = [np.mean(m) for m in galerkin]
    assert means == sorted(means)
    assert max(galerkin[0]) - min(galerkin[0]) > max(means) - min(means)
    assert sum(m < galerkin[-1][0] for m in galerkin[0]) == 2
    assert max(galerkin[0]) < min(medians(results, "fno")[-1])
    assert all(g < 1.1 * p for a, b in zip(galerkin, projection) for g, p in zip(a, b))
    first, last = (results["errors"][n] for n in ("32", "256"))
    worst = [e["pod_galerkin"]["max"] for e in first["linear"]]
    assert max(e["max"] for e in last["fno"]) < min(worst)
    assert max(e["max"] for e in last["fno"]) < last["linear"][0]["pod_galerkin"]["max"]


def test_the_loss_is_lowest_with_the_fewest_runs(results):
    full = read_results(REPO / "results/training_fno.json")["data"]["runs"]
    mean = {n: np.mean([r["loss_per_epoch"][-1] for r in t]) for n, t in results["trainings"].items()}
    mean["256"] = np.mean([r["loss_per_epoch"][-1] for r in full if r["seed"] in results["draws"]])
    assert mean["32"] < mean["64"] < mean["128"] < mean["256"]
    assert {r["optimizer_steps"] for t in results["trainings"].values() for r in t} == {40000}
