from itertools import combinations

import numpy as np
import pytest

from rom_benchmark.benchmark import POINTS, SEED, SPLITS, STORED_POINTS
from rom_benchmark.burgers import random_fields
from rom_benchmark.datasets import (
    MANIFEST, PLATFORM_TOLERANCE, checksum, fingerprint, generate_split, load_split, viscosities,
)  # fmt: skip
from rom_benchmark.results import read_results


def test_no_viscosity_appears_in_two_splits():
    nu = {name: viscosities(s["count"], s["nu"]) for name, s in SPLITS.items()}
    for a, b in combinations(nu, 2):
        gaps = np.abs(nu[a][:, np.newaxis] - nu[b])
        assert gaps.min() > 1e-5, (a, b)
    for name in ("test_extrapolation", "new_test_extrapolation"):
        assert nu[name].max() < nu["train"].min()


def test_only_the_two_splits_of_a_test_pair_share_fields():
    streams = {name: s["field_split"] for name, s in SPLITS.items()}
    assert streams["test_interpolation"] == streams["test_extrapolation"]
    assert streams["new_test_interpolation"] == streams["new_test_extrapolation"]
    assert len(set(streams.values())) == 4


def test_same_bytes_for_any_number_of_threads(tmp_path):
    for threads in (1, 3):
        generate_split("validation", tmp_path / str(threads), count=4, threads=threads)
    one, three = (checksum(tmp_path / t / "validation.npy") for t in ("1", "3"))
    assert one == three


@pytest.mark.parametrize("name", read_results(MANIFEST)["data"])
def test_first_run_matches_the_recorded_dataset(name, tmp_path):
    generate_split(name, tmp_path, count=1)
    u, _ = load_split(name, tmp_path)
    field = random_fields(SEED, SPLITS[name]["field_split"], 1, POINTS)[0]
    assert np.max(np.abs(u[0, 0] - field[:: POINTS // STORED_POINTS])) < 1e-14
    recorded = read_results(MANIFEST)["data"][name]["fingerprint"]
    assert np.max(np.abs(np.subtract(fingerprint(u), recorded))) < PLATFORM_TOLERANCE


def test_every_split_is_recorded():
    assert set(read_results(MANIFEST)["data"]) == set(SPLITS)


def test_recorded_datasets_are_physical():
    for name, split in read_results(MANIFEST)["data"].items():
        assert split["sanity"]["max_abs_mean"] < 1e-14, name
        # The maximum principle: viscosity never raises the largest value.
        assert split["sanity"]["max_abs_value"] < 1 + 1e-12, name
        assert split["sanity"]["max_relative_energy_change_per_save"] < 0, name
