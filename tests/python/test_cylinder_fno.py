from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rom_benchmark import cylinder_fno_search  # noqa: E402
from rom_benchmark.cylinder import Grid  # noqa: E402
from rom_benchmark.cylinder_fields import Flow, to_modes  # noqa: E402
from rom_benchmark.cylinder_fno import (  # noqa: E402
    GRID, Config, SpectralConv, Stepper, VelocityNorm, loss_of, predict, train,
)  # fmt: skip
from rom_benchmark.cylinder_fno_search import BASE, STAGES, load, save, search  # noqa: E402
from rom_benchmark.cylinder_tables import seeds_cell  # noqa: E402
from rom_benchmark.results import read_results  # noqa: E402

SMALL = Config(width=4, modes=4, radial_modes=3, layers=2, rate=1e-3, epochs=1, saves_per_call=2)


@pytest.fixture(scope="module")
def fields():
    """Two runs of a pattern that turns, zero on the last ring like the real flow."""
    angle = 2 * np.pi * np.arange(GRID.angles) / GRID.angles
    rings = np.linspace(1, 0, GRID.rings)[:, None]
    time = np.arange(9)[:, None, None]
    return np.stack([rings * (1 + np.sin(angle * k - 0.3 * time)) for k in (1, 2)])


def test_a_spectral_layer_acts_on_the_modes_as_written():
    layer = SpectralConv(2, 3, 4, 3)
    v = torch.randn(1, 2, 12, 16)
    modes = torch.fft.fft2(v, norm="forward")
    found = torch.fft.fft2(layer(v), norm="forward")
    weight = torch.view_as_complex(layer.weight)
    # Radial wavenumbers 0, 1, 2, -2, -1 are stored in this order.
    for place, radial in enumerate((0, 1, 2, -2, -1)):
        expected = weight[place, 2].T @ modes[0, :, radial, 2]
        assert torch.allclose(found[0, :, radial, 2], expected, atol=1e-6)
    assert torch.max(torch.abs(found[0, :, 3:-2])) < 1e-6
    assert torch.max(torch.abs(found[0, :, :, 4:-3])) < 1e-6


def test_the_norm_is_that_of_the_benchmark_over_the_whole_domain(fields):
    norm = VelocityNorm()(torch.tensor(fields[0], dtype=torch.float32)).numpy()
    whole = Flow(Grid(GRID.angles, GRID.rings, GRID.outer, GRID.outer))
    assert np.allclose(norm, whole.norm(to_modes(fields[0])), rtol=1e-4)


def test_training_repeats_and_lowers_the_loss(fields):
    config = replace(SMALL, rate=1e-2)
    first, record = train(fields, [70.0, 130.0], config, 1, "cpu", steps=30)
    second, _ = train(fields, [70.0, 130.0], config, 1, "cpu", steps=30)
    assert all(torch.equal(a, b) for a, b in zip(first.parameters(), second.parameters()))
    losses = record["loss_per_epoch"]
    assert losses[-1] < 0.7 * losses[0] and record["optimizer_steps"] == 30


def test_a_prediction_has_the_time_asked_for_and_survives_a_file(fields, tmp_path):
    torch.manual_seed(0)
    ones = np.ones(GRID.rings)
    stepper = Stepper(SMALL, fields[0, 0], ones, np.ones((2, GRID.rings)))
    # Three saved times need two calls, and the second one is cut.
    found = predict(stepper, fields[:, 0], [70.0, 130.0], 3)
    assert found.shape == (2, 4, GRID.rings, GRID.angles)
    assert np.allclose(found[:, 0], fields[:, 0], atol=1e-6)
    save(stepper, tmp_path / "weights.pt")
    again = predict(load(SMALL, tmp_path / "weights.pt", "cpu"), fields[:, 0], [70.0, 130.0], 3)
    assert np.array_equal(found, again)


def test_the_search_keeps_the_best_of_every_stage_within_the_budget():
    tried = []

    def run(config):
        tried.append(config)
        # Prefers wide networks and a small rate, and does not care about the rest.
        return 1 / config.width + 100 * config.rate

    best = search(run)
    stopped = read_results(cylinder_fno_search.STOPPED)["data"]["trials"]
    assert len(tried) == 1 + 2 * len(STAGES) <= cylinder_fno_search.BUDGET - len(stopped)
    assert len(set(tried)) == len(tried)
    assert tried[0] == BASE and (best.width, best.rate) == (40, 1e-3)
    assert (best.modes, best.layers, best.epochs) == (BASE.modes, BASE.layers, BASE.epochs)


def test_a_failed_trial_is_never_chosen():
    assert search(lambda config: 1.0 if config == BASE else np.inf) == BASE


def test_the_loss_sees_small_structures_that_the_velocity_hides(fields):
    stepper = Stepper(SMALL, fields[0, 0], np.ones(GRID.rings), np.ones((2, GRID.rings)))
    norm, scale, target = VelocityNorm(), torch.ones(1), torch.zeros(1, 1, GRID.rings, GRID.angles)
    angle = 2 * np.pi * torch.arange(GRID.angles) / GRID.angles
    smooth, rough = (torch.zeros_like(target) + torch.sin(k * angle) for k in (1, 40))
    velocity = [float(norm(w)) for w in (smooth, rough)]
    total = [float(loss_of(stepper, norm, w, target, scale)) for w in (smooth, rough)]
    assert velocity[1] < 0.1 * velocity[0]
    # The vorticity of both is equally large, a sine with a mean square of one half.
    assert np.allclose(np.subtract(total, velocity), 0.5**0.5, rtol=1e-4)


def test_a_cell_over_seeds_keeps_failures_visible():
    good = {"median": 0.1, "max": 0.4, "broken": 0}
    assert seeds_cell([good, {**good, "median": 0.3, "max": 0.5}]) == "0.2 ± 0.1 / 0.5"
    broken = {"median": None, "max": None, "broken": 20}
    assert seeds_cell([good, broken]) == "infinite / infinite (20 broken)"
