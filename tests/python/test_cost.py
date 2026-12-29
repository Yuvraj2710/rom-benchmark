import os

import numpy as np
import pytest
import torch

from rom_benchmark import cost
from rom_benchmark.burgers import grid
from rom_benchmark.cost import (
    correction_cost_study, dmd_bytes, galerkin_bytes, in_turn, require_quiet_machine, spread,
    time_cpp, time_fno,
)  # fmt: skip
from rom_benchmark.dmd import fit
from rom_benchmark.galerkin import assemble
from rom_benchmark.learned_correction import PLAIN, formula_rows
from rom_benchmark.pod import fourier_basis
from rom_benchmark.training import GRID, Config

FIELD = np.sin(grid(64))


def test_busy_machine_is_refused(monkeypatch):
    monkeypatch.setattr(os, "getloadavg", lambda: (3.0, 0.0, 0.0))
    with pytest.raises(RuntimeError, match="load average"):
        require_quiet_machine()


def test_both_solvers_can_be_timed():
    full = time_cpp(FIELD, 0.1, 0.01, 3, saves=5)
    reduced = time_cpp(FIELD, 0.1, 0.01, 3, assemble(fourier_basis(64, 7)), saves=5)
    for timing in (full, reduced):
        assert timing["repeats"] == 3
        assert 0 < timing["min"] <= timing["median"] <= timing["max"]


def test_memory_follows_from_the_array_sizes():
    rank, points = 7, 64
    numbers = points * rank + rank + rank * rank * (rank + 1) // 2
    assert galerkin_bytes(assemble(fourier_basis(points, rank))) == 8 * numbers
    run = np.array([0.9**n * FIELD + 0.5**n * np.cos(grid(64)) for n in range(6)])
    # Modes, eigenvalues and amplitudes are complex, with 16 bytes each.
    assert dmd_bytes(fit(run, 2)) == 16 * (points * 2 + 2 + 2)


def test_spread():
    assert spread([3.0, 1.0, 2.0]) == {"median": 2.0, "min": 1.0, "max": 3.0, "repeats": 3}


def test_a_coarse_solver_can_be_timed_with_output_on_a_finer_grid():
    timing = time_cpp(FIELD, 0.1, 0.01, 3, saves=5, output_points=256)
    assert timing["repeats"] == 3 and timing["min"] > 0


def test_the_network_is_timed_on_one_thread_and_the_setting_is_restored():
    before = torch.get_num_threads()
    timing = time_fno(np.sin(grid(GRID)), 0.05, Config(4, 4, 2, 1e-3, 1), 3, saves=2)
    assert timing["repeats"] == 3 and timing["min"] > 0
    assert torch.get_num_threads() == before


def test_methods_take_turns_and_each_round_starts_with_another():
    order = []
    methods = {name: lambda name=name: order.append(name) or [1.0, 3.0] for name in "abc"}
    assert in_turn(methods, 3)["b"] == {"median": 2.0, "min": 1.0, "max": 3.0, "repeats": 6}
    assert "".join(order) == "abcbcacab"


def test_the_corrected_solver_is_timed_next_to_the_plain_ones(monkeypatch):
    monkeypatch.setattr(cost, "require_quiet_machine", lambda: 0.0)
    online = correction_cost_study(formula_rows(cost.NU), rounds=2, repeats=2)["online"]
    assert set(online) == {*map(str, PLAIN), "formula", "learned"}
    assert all(t["repeats"] == 4 and t["min"] > 0 for t in online.values())
