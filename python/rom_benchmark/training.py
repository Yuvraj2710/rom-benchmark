"""Train the FNO to advance a field by one or more saved times, and roll it out."""

import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from rom_benchmark.datasets import SAVES
from rom_benchmark.fno import FNO, parameter_count

# The training fields have no content above mode 256 beyond 1e-9, so a finer
# grid would cost time and add no information.
GRID = 512
BATCH = 64


@dataclass(frozen=True)
class Config:
    width: int
    modes: int
    layers: int
    rate: float
    epochs: int
    # Records of version 1.0.0 do not have the settings below. The defaults describe them.
    saves_per_call: int = 1  # saved times that one call predicts
    conserve_mean: bool = False
    energy_weight: float = 0.0  # of the energy error in the loss
    calls_per_example: int = 1  # length of the rollouts in training


class Stepper(nn.Module):
    """Adds learned changes to the field, one for each saved time that it predicts.

    One step changes the field by about one percent. A network that predicts
    the field itself would spend its accuracy on reproducing its input.
    """

    def __init__(self, network, scale, conserve_mean=False):
        super().__init__()
        self.network = network
        self.conserve_mean = conserve_mean
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))

    def forward(self, u, nu):
        change = self.network(u, nu)
        if self.conserve_mean:
            change = change - change.mean(dim=-1, keepdim=True)
        return u[:, None] + self.scale.reshape(-1, 1) * change


def build(config, scale):
    """The untrained network of a configuration. scale has one value per predicted time."""
    network = FNO(config.width, config.modes, config.layers, config.saves_per_call)
    return Stepper(network, scale, config.conserve_mean)


def roll(stepper, u, nu, calls):
    """Fields [batch, time, x] from repeated calls, each starting from the last field."""
    fields = []
    for _ in range(calls):
        fields.append(stepper(u, nu))
        u = fields[-1][:, -1]
    return torch.cat(fields, dim=1)


def default_device():
    return "mps" if torch.backends.mps.is_available() else "cpu"


def coarsen(u, points=GRID):
    """Every n-th grid point. Exact for fields the coarse grid resolves."""
    if u.shape[-1] % points:
        raise ValueError(f"cannot take {points} of {u.shape[-1]} points evenly")
    return u[..., :: u.shape[-1] // points]


def refine(u, points):
    """Trigonometric interpolation to a grid of at least as many points."""
    coarse = u.shape[-1]
    if points == coarse:
        return u
    with np.errstate(invalid="ignore", over="ignore"):
        modes = np.fft.rfft(u, norm="forward")
        # The highest coarse mode stands for a pair of modes on the fine grid.
        modes[..., -1] /= 2
        return np.fft.irfft(modes, n=points, norm="forward")


def _tensor(a, device):
    return torch.as_tensor(np.array(a, dtype=np.float32), device=device)


def relative_loss(predicted, target):
    """Mean relative L2 error, the quantity that the benchmark reports."""
    return ((predicted - target).norm(dim=-1) / target.norm(dim=-1)).mean()


def energy_loss(predicted, target):
    """Mean size of the relative energy error, also a reported metric."""
    # Subtracting two nearly equal energies would lose most digits in single precision.
    difference = ((predicted - target) * (predicted + target)).sum(dim=-1)
    return (difference.abs() / target.square().sum(dim=-1)).mean()


def _wait(device):
    # Work on the GPU is queued. Without this the clock would stop too early.
    if device == "mps":
        torch.mps.synchronize()


def train(u, nu, config, seed, device=None):
    """Fit a Stepper to u[run, time, x] and return it with a record of the run.

    Validation data plays no part here. The weights after the last epoch are
    the result, so nothing is selected inside a run.

    An epoch is one pass over the starting fields. With several target times
    there are slightly fewer of them, because the last target must lie in the
    data. The number of optimizer steps does not depend on this.
    """
    device = device or default_device()
    fields = coarsen(u)
    runs, saves = fields.shape[0], fields.shape[1] - 1
    ahead = config.saves_per_call
    # Later times differ more from the start, so each has its own scale.
    scale = [np.sqrt(np.mean((fields[:, k:] - fields[:, :-k]) ** 2)) for k in range(1, ahead + 1)]
    # Initial weights and batches are drawn on the CPU, so that a seed means the
    # same on every device and the global generator is left alone.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        stepper = build(config, scale).to(device)
    shuffle = torch.Generator().manual_seed(seed)
    fields, viscosity = _tensor(fields, device), _tensor(nu, device)
    reach = ahead * config.calls_per_example
    starts = saves - reach + 1
    count = runs * starts
    steps = config.epochs * -(-runs * saves // BATCH)
    offsets = torch.arange(1, reach + 1, device=device)
    optimizer = torch.optim.Adam(stepper.parameters(), lr=config.rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    losses, done = [], 0
    _wait(device)
    start = time.perf_counter()
    while done < steps:
        batches = torch.randperm(count, generator=shuffle).split(BATCH)[: steps - done]
        total = torch.zeros((), device=device)
        for pairs in batches:
            run = (pairs // starts).to(device)
            step = (pairs % starts).to(device)
            targets = fields[run[:, None], step[:, None] + offsets]
            predicted = roll(stepper, fields[run, step], viscosity[run], config.calls_per_example)
            loss = relative_loss(predicted, targets)
            if config.energy_weight:
                loss = loss + config.energy_weight * energy_loss(predicted, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.detach() * len(pairs)
        losses.append(total / sum(len(pairs) for pairs in batches))
        done += len(batches)
    _wait(device)
    seconds = time.perf_counter() - start
    history = torch.stack(losses).cpu().tolist()
    return stepper, {
        "config": asdict(config),
        "seed": seed,
        "device": device,
        "parameters": parameter_count(stepper),
        "optimizer_steps": steps,
        "seconds": seconds,
        # Includes the energy term, if there is one. The last pass may be cut short.
        # JSON has no NaN. None marks an epoch in which training broke down.
        "loss_per_epoch": [x if np.isfinite(x) else None for x in history],
    }


def predict(stepper, initial, nu, saves=SAVES):
    """Fields u[run, time, x] from the initial fields alone, on their own grid."""
    device = stepper.scale.device
    u, viscosity = _tensor(coarsen(initial), device), _tensor(nu, device)
    calls = -(-saves // stepper.scale.numel())
    with torch.no_grad():
        # The last call may reach beyond the last time asked for.
        later = roll(stepper, u, viscosity, calls)[:, :saves]
    rollout = torch.cat([u[:, None], later], dim=1).cpu().numpy().astype(float)
    return refine(rollout, initial.shape[-1])
