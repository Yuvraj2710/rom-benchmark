import json

import numpy as np
import pytest
import torch

from rom_benchmark import learned_correction as lc
from rom_benchmark.burgers import grid, solve
from rom_benchmark.coarse import predict_coarse
from rom_benchmark.learned_correction import (
    KEPT, TOTAL, Config, Correction, add_to_output, coefficients, filter_rows, finalists,
    first_round, formula_rows, loss_of, operations_per_step, roll, search, second_round,
    solve_corrected, stops, train, work_limit,
)  # fmt: skip

POINTS, STEPS = 256, 40
NU = np.array([0.03, 0.04, 0.05, 0.09])


@pytest.fixture(scope="module")
def runs():
    x = grid(POINTS)
    fields = [0.3 + 0.7 * np.sin(x) + 0.3 * np.cos(2 * x + 1), np.sin(2 * x), np.cos(x) - 0.4 * np.sin(3 * x)]
    fields.append(1.5 * np.sin(x + 1))
    return np.array([solve(f, nu, 0.005, 4, STEPS) for f, nu in zip(fields, NU)])


def new(config, seed=0):
    torch.manual_seed(seed)
    return Correction(config)


def pole_field(nu, depth, points=POINTS):
    """The Fourier coefficients of one pole at a distance from the real axis."""
    k = np.arange(TOTAL)
    modes = np.zeros(points // 2 + 1, dtype=complex)
    modes[:TOTAL] = np.where(k > 0, 2j * nu * np.exp(-1j * k * (0.7 - 1j * depth)), 0)
    return np.fft.irfft(modes, n=points, norm="forward")


@pytest.mark.parametrize("config", [c for c in second_round() if c.unroll == 1])
def test_training_code_and_solver_agree(runs, config):
    correction = new(config)
    start = coefficients(runs[:, 0])[:, :KEPT]
    with torch.no_grad():
        trained = roll(correction, start, torch.as_tensor(NU), STEPS).numpy()
    fields = solve_corrected(filter_rows(correction, NU), runs[:, 0], NU, STEPS)
    assert np.max(np.abs(coefficients(fields[:, 1:]).numpy() - trained)) < 1e-13
    # The correction must do something, or the comparison would mean little.
    plain = predict_coarse(runs[:, 0], NU, {"points": 96, "steps_per_save": 1}, STEPS)
    assert np.max(np.abs(fields - plain)) > 1e-6


def test_formula_is_exact_for_one_pole():
    nu = np.array([0.03, 0.08])
    fields = np.array([pole_field(v, 0.1) for v in nu])
    exact = np.fft.rfft(fields, norm="forward")[:, :TOTAL]
    rows = formula_rows(nu).view(complex)
    factor, high = rows[:, :KEPT], rows[:, 2 * KEPT : KEPT + TOTAL]
    z = np.fft.irfft(factor * exact[:, :KEPT], n=128, norm="forward")
    added = high * np.fft.rfft(z**2, norm="forward")[:, KEPT:TOTAL]
    # Two wavenumbers below 32 cannot reach 63.
    assert np.allclose(added[:, :-1], exact[:, KEPT:-1], rtol=1e-10, atol=0)
    assert np.all(added[:, -1] == 0)


def test_formula_improves_the_coarse_solver(runs):
    def error(fields):
        return np.sqrt(np.mean((fields - runs) ** 2, axis=(1, 2)))

    plain = predict_coarse(runs[:, 0], NU, {"points": 96, "steps_per_save": 1}, STEPS)
    corrected = solve_corrected(formula_rows(NU), runs[:, 0], NU, STEPS)
    assert np.all(error(corrected) < 0.5 * error(plain)), (error(corrected), error(plain))


@pytest.mark.parametrize("config", first_round())
def test_every_form_follows_a_shift_and_ignores_the_mean(runs, config):
    correction = new(config)
    states = coefficients(runs[:, -1])
    k = torch.arange(TOTAL, dtype=torch.float64)
    # A multiple of the spacing of both grids that the products use.
    phase = torch.exp(-1j * k * 2 * np.pi * 3 / 32)
    moved = states * phase
    moved[:, 0] += 0.7
    with torch.no_grad():
        filters = correction.filters(torch.as_tensor(NU))
        before = correction.added(states, filters)
        after = correction.added(moved, filters)
    assert torch.max(torch.abs(after - before * phase[KEPT:])) < 1e-12 * torch.max(torch.abs(before))


def test_scaled_filters_know_the_symmetry_of_the_equation(runs):
    correction = new(Config("product", True, 0))
    states = coefficients(runs[:, -1])
    with torch.no_grad():
        a = correction.added(states, correction.filters(torch.as_tensor(NU)))
        b = correction.added(3 * states, correction.filters(torch.as_tensor(3 * NU)))
    assert torch.max(torch.abs(b - 3 * a)) < 1e-12 * torch.max(torch.abs(a))


def test_output_keeps_the_low_wavenumbers(runs):
    fields = add_to_output(new(Config("product", False, 0)), runs, NU)
    before, after = coefficients(runs), coefficients(fields)
    assert torch.max(torch.abs(after[..., :KEPT] - before[..., :KEPT])) < 1e-15
    assert torch.max(torch.abs(after[..., KEPT:] - before[..., KEPT:])) > 1e-9


def test_loss_is_relative_to_what_is_missing(runs):
    exact = coefficients(runs[:, -1])
    missing = torch.zeros_like(exact)
    missing[:, KEPT:] = exact[:, KEPT:]
    assert float(loss_of(0.5 * missing, exact)) == pytest.approx(0.5, rel=1e-2)


@pytest.mark.parametrize("unroll", [0, 2])
def test_training_repeats_and_lowers_the_loss(runs, monkeypatch, unroll):
    monkeypatch.setattr(lc, "ROUND_ONE", {"steps": 600, "batch": 8})
    monkeypatch.setattr(lc, "IN_SOLVER", {"steps": 600, "batch": 8})
    config = Config("product", True, unroll)
    state = torch.random.get_rng_state()
    first, record = train(runs, NU, config, 5)
    second, again = train(runs, NU, config, 5)
    assert torch.equal(torch.random.get_rng_state(), state)
    assert torch.equal(first.high, second.high) and record["loss"] == again["loss"]
    assert record["loss"][-1] < 0.5 * record["loss"][0], record["loss"]


def test_only_the_product_runs_in_the_solver():
    with pytest.raises(ValueError):
        filter_rows(new(Config("cubic", True, 0)), NU)


def test_work_stays_within_the_limit():
    assert work_limit() == pytest.approx(16483, abs=1)
    for config in first_round() + second_round():
        assert operations_per_step(config) <= work_limit()
    # The rules say that the other forms do not fit together with their effect.
    effect = operations_per_step(Config("product", True, 1)) - operations_per_step(
        Config("product", True, 0)
    )
    for form in ("cubic", "pointwise"):
        assert operations_per_step(Config(form, True, 0)) + effect > work_limit()


def test_rounds_match_the_rules():
    assert (len(first_round()), len(second_round())) == (6, 6)
    assert finalists([("a", 1.0), ("b", 1.3), ("c", 1.1)]) == ["a", "c"]
    assert finalists([("a", 1.0), ("b", 1.1), ("c", 1.1), ("d", 1.05)]) == ["a", "d", "b"]
    trials = [{"exact_input": {"low": v}} for v in (None, 2.0)]
    assert stops(trials, {"128": {"low": 1.9}})
    assert not stops(trials, {"128": {"low": 2.1}})


def _fake_trial(scores):
    def run(job):
        path, config, data = job
        run.jobs.append((path.name, config, data))
        return {"score": scores(config, data), "exact_input": {"low": 1.0}}

    run.jobs = []
    return run


def test_search_chooses_at_low_viscosity(monkeypatch, tmp_path):
    def scores(config, data):
        if data == "low":
            return 1.0 if config.unroll == 4 else 2.0
        return {0: 5.0, 1: 1.0, 4: 1.1, 16: 9.0}[config.unroll]

    trial = _fake_trial(scores)
    monkeypatch.setattr(lc, "references", lambda: {"all": {"128": {"low": 1.5}}})
    monkeypatch.setattr(lc, "run_trial", trial)
    result = search(tmp_path, map)
    assert result["chosen"] == {"form": "product", "scaled": True, "unroll": 4}
    assert [name for name, _, _ in trial.jobs] == [f"trial_{i:02}.json" for i in range(1, 16)]
    assert [data for _, _, data in trial.jobs] == ["all"] * 12 + ["low"] * 3


def test_search_stops_after_the_first_round(monkeypatch, tmp_path):
    trial = _fake_trial(lambda config, data: 1.0)
    monkeypatch.setattr(lc, "references", lambda: {"all": {"128": {"low": 0.5}}})
    monkeypatch.setattr(lc, "run_trial", trial)
    result = search(tmp_path, map)
    assert result["stopped"] and result["chosen"] is None and len(trial.jobs) == 6


@pytest.mark.parametrize("config", [Config("cubic", True, 0), Config("product", False, 1)])
def test_a_finished_trial_is_read_and_not_repeated(runs, monkeypatch, tmp_path, config):
    settings = {"steps": 20, "batch": 4}
    monkeypatch.setattr(lc, "ROUND_ONE", settings)
    monkeypatch.setattr(lc, "IN_SOLVER", settings)
    monkeypatch.setattr(lc, "LAST", STEPS)
    threads = torch.get_num_threads()
    monkeypatch.setattr(lc, "load_data", lambda: {"all": ((runs, NU), (runs, NU))})
    job = (tmp_path / "trial.json", config, "all")
    record = lc.run_trial(job)
    torch.set_num_threads(threads)
    assert ("exact_input" in record) == (config.unroll == 0)
    monkeypatch.setattr(lc, "load_data", None)
    assert lc.run_trial(job) == json.loads(json.dumps(record))
    with pytest.raises(ValueError):
        lc.run_trial((job[0], config, "low"))


def test_a_broken_run_does_not_stop_the_others(runs):
    rows = formula_rows(NU)
    rows[1] *= 1e200
    fields = solve_corrected(rows, runs[:, 0], NU, 5)
    whole = solve_corrected(formula_rows(NU), runs[:, 0], NU, 5)
    assert np.isnan(fields[1]).all()
    assert np.array_equal(fields[[0, 2, 3]], whole[[0, 2, 3]])
    # Eight runs share four processes, so here a broken run has a neighbour.
    twice = solve_corrected(np.tile(rows, (2, 1)), np.tile(runs[:, 0], (2, 1)), np.tile(NU, 2), 5)
    assert np.array_equal(twice, np.tile(fields, (2, 1, 1)), equal_nan=True)
