from itertools import combinations

import numpy as np
import pytest

from rom_benchmark import cylinder_data
from rom_benchmark.cylinder import Grid
from rom_benchmark.cylinder_data import (
    DT, FIRST, GRID, MANIFEST, NEW, NEW_MANIFEST, SAVE_EVERY, SPLITS, STORED, T, generate_split,
    load_split, reynolds_numbers,
)  # fmt: skip
from rom_benchmark.cylinder_design import DESIGN_STREAM, initial_field
from rom_benchmark.results import REPO, read_results

COARSE, KEPT = Grid(96, 57), Grid(64, 57)


def test_settings_follow_from_the_studies():
    first = read_results(REPO / "results/cylinder_design.json")["data"]["chosen"]
    rings = read_results(REPO / "results/cylinder_design_rings.json")["data"]["chosen"]
    assert first["rings"] is None
    assert (T, GRID.angles, GRID.rings, DT) == (first["T"], first["angles"], rings, first["dt"])


def test_no_reynolds_number_appears_in_two_splits():
    numbers = {name: reynolds_numbers(name) for name in SPLITS}
    for a, b in combinations(numbers, 2):
        assert np.abs(numbers[a][:, None] - numbers[b]).min() > 0.1, (a, b)
    assert numbers["test_extrapolation"].min() > numbers["train"].max()


def test_only_the_test_splits_share_their_starts():
    streams = {name: s["stream"] for name, s in SPLITS.items()}
    assert streams["test_interpolation"] == streams["test_extrapolation"]
    assert streams["new_test_interpolation"] == streams["new_test_extrapolation"]
    assert len({*streams.values(), DESIGN_STREAM}) == 5


@pytest.fixture
def short_waits(monkeypatch):
    monkeypatch.setattr("rom_benchmark.cylinder_design.WAIT", (1.0, 2.0))
    monkeypatch.setattr("rom_benchmark.cylinder_design.SPIN", 5.0)


def test_runs_are_stored_without_loss_and_repeat(tmp_path, short_waits):
    settings = {"count": 2, "grid": COARSE, "stored": KEPT, "dt": 0.01, "saves": 3}
    for threads in (1, 2):
        generate_split("test_interpolation", tmp_path / str(threads), threads=threads, **settings)
    one, two = (load_split("test_interpolation", tmp_path / t)[0] for t in "12")
    assert one.shape == (2, 4, 57, 64) and np.array_equal(one, two)
    start = initial_field(COARSE, 0.01, SPLITS["test_interpolation"]["stream"], 1)
    # Angles that both grids share.
    assert np.allclose(one[1, 0][:, ::2], start[:, ::3], atol=1e-10)


def test_the_stored_grid_holds_every_mode_of_the_solver():
    assert (GRID.angles - 1) // 3 < STORED.angles // 2 and STORED.rings == GRID.rings
    assert np.isclose(SAVE_EVERY / DT, round(SAVE_EVERY / DT))


def test_recorded_differences_are_found():
    split = {"sha256": {"a": "x"}, "fingerprint": [1.0, 2.0]}
    recorded = {"probe": [0.0], "splits": {"train": split}}
    changed = {"probe": [0.5], "splits": {"train": {**split, "fingerprint": [1.0, 2.25]}}}
    found = cylinder_data.compare(changed, recorded)
    assert found["probe"]["largest_difference"] == 0.5
    assert found["train"] == {"identical": True, "largest_difference": 0.25}


def test_a_short_run_matches_the_recorded_one():
    recorded = read_results(MANIFEST)["data"]["probe"]
    assert np.max(np.abs(np.subtract(cylinder_data.probe(), recorded))) < 1e-9


@pytest.mark.parametrize("manifest, names", [(MANIFEST, FIRST), (NEW_MANIFEST, NEW)])
def test_recorded_datasets_are_complete_and_physical(manifest, names):
    splits = read_results(manifest)["data"]["splits"]
    assert set(splits) == set(names)
    for name, split in splits.items():
        assert split["shape"] == [SPLITS[name]["count"], 251, STORED.rings, STORED.angles]
        assert split["summary"]["largest_slip"] < 1e-12, name
        # Periodic after T, and shedding in every run.
        assert max(split["summary"]["drift"]) < 0.05 and min(split["summary"]["lift"]) > 0.1, name
