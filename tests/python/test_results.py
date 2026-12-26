import json

import numpy as np
import pytest

from rom_benchmark.results import read_results, write_results


def test_results_carry_complete_provenance(tmp_path):
    path = tmp_path / "r.json"
    write_results(path, {"error": 0.1}, seed=7)
    content = read_results(path)
    origin = content["provenance"]
    assert content["data"] == {"error": 0.1}
    assert origin["seed"] == 7
    assert len(origin["git"]["commit"]) == 40
    assert origin["libraries"]["numpy"] == np.__version__
    assert origin["cpp"]["compiler"] and origin["cpp"]["eigen"] == "5.0.1"
    assert "-ffp-contract=off" in origin["cpp"]["flags"]
    assert origin["hardware"]["cpu"] and origin["hardware"]["memory_bytes"] > 0


@pytest.mark.parametrize("seed", [None, 1.0, True])
def test_seed_is_required(tmp_path, seed):
    with pytest.raises(TypeError):
        write_results(tmp_path / "r.json", {}, seed=seed)


def test_nan_is_refused_and_leaves_no_file(tmp_path):
    path = tmp_path / "r.json"
    with pytest.raises(ValueError):
        write_results(path, {"error": float("nan")}, seed=0)
    assert not path.exists()


def test_missing_provenance_is_refused(tmp_path):
    path = tmp_path / "r.json"
    path.write_text(json.dumps({"data": {}, "provenance": {"seed": 1}}))
    with pytest.raises(ValueError, match="hardware"):
        read_results(path)
