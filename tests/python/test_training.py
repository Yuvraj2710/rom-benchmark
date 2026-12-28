from dataclasses import replace

import numpy as np
import pytest
import torch

from rom_benchmark.burgers import grid, solve
from rom_benchmark.metrics import energy_error, relative_l2
from rom_benchmark.training import (
    GRID, Config, Stepper, build, coarsen, energy_loss, predict, refine, relative_loss, roll,
    train,
)  # fmt: skip

TINY = Config(width=8, modes=8, layers=2, rate=1e-2, epochs=50)
NU = np.array([0.03, 0.05, 0.07, 0.09])


def small_runs(phases):
    x = grid(GRID)
    fields = [0.6 * np.sin(x + p) + 0.3 * np.cos(2 * x - p) for p in phases]
    return np.array([solve(f, nu, 0.002, 10, 20) for f, nu in zip(fields, NU)])


@pytest.fixture(scope="module")
def runs():
    return small_runs([0.0, 1.0, 2.0, 3.0])


@pytest.fixture(scope="module")
def trained(runs):
    return train(runs, NU, TINY, seed=1, device="cpu")


class Double(torch.nn.Module):
    """A network whose output is known: the field times viscosity."""

    def forward(self, u, nu):
        return (u * nu[:, None])[:, None]


def test_rollout_applies_the_step_repeatedly_from_the_initial_field():
    initial = np.array([np.sin(grid(2 * GRID)), np.cos(3 * grid(2 * GRID))])
    nu = np.array([0.5, 0.25])
    prediction = predict(Stepper(Double(), 2.0), initial, nu, saves=3)
    growth = (1 + 2 * nu[:, None]) ** np.arange(4)
    assert np.allclose(prediction, growth[..., None] * initial[:, None], rtol=0, atol=1e-5)


def test_refine_is_exact_for_resolved_fields_and_undone_by_coarsen():
    def field(n):
        return 0.2 + np.sin(3 * grid(n)) + np.cos(7 * grid(n))

    assert np.allclose(refine(field(16), 64), field(64), rtol=0, atol=1e-13)
    rough = np.random.default_rng(0).normal(size=(3, 16))
    assert np.allclose(coarsen(refine(rough, 64), 16), rough, rtol=0, atol=1e-13)


def test_loss_is_the_reported_metric(runs):
    a, b = runs[0, :5], runs[0, 1:6]
    loss = relative_loss(torch.tensor(a), torch.tensor(b)).item()
    assert loss == pytest.approx(relative_l2(a, b).mean(), rel=1e-12)


def test_training_beats_persistence_on_unseen_fields(trained):
    unseen = small_runs([0.5, 1.5, 2.5, 3.5])
    prediction = predict(trained[0], unseen[:, 0], NU, saves=20)
    error = relative_l2(prediction, unseen)[:, -1]
    persistence = relative_l2(unseen[:, 0], unseen[:, -1])
    assert np.median(error) < 0.2 * np.median(persistence)


def test_training_pairs_each_field_with_its_own_viscosity():
    # One field at several viscosities: only the viscosity tells the runs apart.
    field = 0.6 * np.sin(grid(GRID)) + 0.3 * np.cos(2 * grid(GRID))

    def solutions(nu):
        return np.array([solve(field, n, 0.002, 50, 20) for n in nu])

    stepper, _ = train(solutions(NU), NU, replace(TINY, epochs=200), seed=1, device="cpu")
    unseen = np.array([0.04, 0.08])
    reference = solutions(unseen)
    prediction = predict(stepper, reference[:, 0], unseen, saves=20)
    difference = np.linalg.norm(reference[0, -1] - reference[1, -1])
    error = np.linalg.norm(prediction[:, -1] - reference[:, -1], axis=-1)
    assert np.max(error) < 0.3 * difference


def test_record_describes_the_run(trained):
    stepper, record = trained
    assert record["parameters"] == sum(p.numel() for p in stepper.parameters())
    assert record["optimizer_steps"] == 50 * 2  # 80 pairs in batches of 64
    assert record["seconds"] > 0
    assert len(record["loss_per_epoch"]) == 50
    assert record["loss_per_epoch"][-1] < record["loss_per_epoch"][0]


def test_a_seed_fixes_the_result_and_leaves_the_global_generator_alone(runs):
    state = torch.get_rng_state()
    short = replace(TINY, epochs=2)
    models = []
    for seed in (1, 1, 2):
        models.append(train(runs, NU, short, seed=seed, device="cpu")[0])
        assert torch.equal(state, torch.get_rng_state())
        # Without this, weights drawn from the global generator would also repeat.
        torch.rand(1)
        state = torch.get_rng_state()
    weights = [torch.cat([p.flatten() for p in m.parameters()]) for m in models]
    assert torch.equal(weights[0], weights[1])
    assert not torch.allclose(weights[0], weights[2])


def test_a_broken_rollout_gets_an_infinite_error(runs):
    prediction = predict(Stepper(Double(), 1e30), runs[:, 0], NU, saves=3)
    assert np.all(np.isinf(relative_l2(prediction, runs[:, :4])[:, -1]))


class Lines(torch.nn.Module):
    """Predicts three times at once: the field plus 1, 2 and 3 times the scale."""

    def forward(self, u, nu):
        return torch.ones(len(u), 3, u.shape[-1])


@pytest.mark.parametrize("saves", [2, 3, 7])
def test_rollout_with_several_times_per_call_restarts_from_the_last_one(saves):
    initial = np.array([np.sin(grid(GRID)), np.cos(grid(GRID))])
    prediction = predict(Stepper(Lines(), [1.0, 2.0, 3.0]), initial, np.ones(2), saves)
    expected = initial[:, None] + np.arange(saves + 1)[:, None]
    assert np.allclose(prediction, expected, rtol=0, atol=1e-5)


def test_training_with_several_times_per_call(runs, trained):
    config = replace(TINY, saves_per_call=4)
    stepper, record = train(runs, NU, config, seed=1, device="cpu")
    # 68 starting fields instead of 80, but the same number of optimizer steps.
    assert record["optimizer_steps"] == trained[1]["optimizer_steps"]
    changes = [np.sqrt(np.mean((runs[:, k:] - runs[:, :-k]) ** 2)) for k in (1, 2, 3, 4)]
    assert stepper.scale.numpy() == pytest.approx(changes, rel=1e-3)
    unseen = small_runs([0.5, 1.5, 2.5, 3.5])
    error = relative_l2(predict(stepper, unseen[:, 0], NU, saves=20), unseen)
    persistence = relative_l2(unseen[:, :1], unseen)
    # Every time, because targets in the wrong order would spoil only some of them.
    assert np.all(np.median(error, axis=0)[1:] < 0.5 * np.median(persistence, axis=0)[1:])


def test_the_last_pass_is_cut_to_the_number_of_steps(runs):
    config = replace(TINY, epochs=3, saves_per_call=18)
    # 12 starting fields give one batch, 80 pairs would give two.
    _, record = train(runs, NU, config, seed=1, device="cpu")
    assert record["optimizer_steps"] == len(record["loss_per_epoch"]) == 6


def test_the_mean_is_conserved_for_any_weights_and_every_predicted_time():
    initial = 0.3 + np.array([np.sin(grid(GRID)), np.cos(3 * grid(GRID))])

    def drift(conserve):
        torch.manual_seed(1)
        config = replace(TINY, saves_per_call=2, conserve_mean=conserve)
        prediction = predict(build(config, [1.0, 2.0]), initial, NU[:2], saves=20)
        assert np.max(np.abs(prediction[:, -1] - initial)) > 0.01
        return np.max(np.abs(prediction.mean(axis=-1) - 0.3))

    assert drift(True) < 1e-6
    assert drift(False) > 1e-3


def test_energy_loss_is_the_reported_metric(runs):
    a, b = runs[:, 5], runs[:, 6]
    expected = np.abs(energy_error(a, b)).mean()
    assert energy_loss(torch.tensor(a), torch.tensor(b)).item() == pytest.approx(expected, rel=1e-10)
    # Too much energy in one run must not make up for too little in another.
    pair = torch.tensor(np.array([0.9 * b[0], 1.1 * b[0]]))
    assert energy_loss(pair, torch.tensor(b[[0, 0]])).item() == pytest.approx(0.2, rel=1e-6)


def test_the_energy_term_lowers_the_energy_error(runs):
    def error(weight):
        config = replace(TINY, energy_weight=weight)
        stepper, _ = train(runs, NU, config, seed=1, device="cpu")
        # Single steps, because this is what the loss sees.
        steps = [stepper(torch.tensor(runs[:, i], dtype=torch.float32), torch.tensor(NU).float())
                 for i in range(20)]  # fmt: skip
        predicted = torch.stack([s[:, 0] for s in steps], dim=1).detach().numpy()
        return np.mean(np.abs(energy_error(predicted.astype(float), runs[:, 1:])))

    assert error(10.0) < 0.7 * error(0.0)


def test_the_gradient_passes_through_every_call_of_a_rollout():
    class Growth(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.rate = torch.nn.Parameter(torch.tensor(0.5))

        def forward(self, u, nu):
            return self.rate * u[:, None]

    network = Growth()
    fields = roll(Stepper(network, 1.0), torch.ones(1, 1), torch.ones(1), 3)
    assert fields[0, :, 0].tolist() == pytest.approx([1.5, 1.5**2, 1.5**3])
    fields[0, -1, 0].backward()
    assert network.rate.grad.item() == pytest.approx(3 * 1.5**2)


@pytest.mark.parametrize("ahead", [1, 2])
def test_training_on_rollouts(runs, trained, ahead):
    config = replace(TINY, calls_per_example=3, saves_per_call=ahead)
    stepper, record = train(runs, NU, config, seed=1, device="cpu")
    assert record["optimizer_steps"] == trained[1]["optimizer_steps"]
    assert stepper.scale.numel() == ahead
    unseen = small_runs([0.5, 1.5, 2.5, 3.5])
    error = relative_l2(predict(stepper, unseen[:, 0], NU, saves=20), unseen)
    persistence = relative_l2(unseen[:, :1], unseen)
    assert np.all(np.median(error, axis=0)[1:] < 0.5 * np.median(persistence, axis=0)[1:])


def test_the_longest_rollout_uses_the_last_saved_time(runs):
    config = replace(TINY, epochs=1, calls_per_example=5, saves_per_call=4)
    # One starting field per run is left, and its last target is the last field.
    _, record = train(runs, NU, config, seed=1, device="cpu")
    assert all(np.isfinite(record["loss_per_epoch"]))
