"""Train the FNO to advance a field by one saved time, and roll it out."""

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


class Stepper(nn.Module):
    """Adds a learned change to the field.

    One step changes the field by about one percent. A network that predicts
    the field itself would spend its accuracy on reproducing its input.
    """

    def __init__(self, network, scale):
        super().__init__()
        self.network = network
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))

    def forward(self, u, nu):
        return u + self.scale * self.network(u, nu)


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


def _wait(device):
    # Work on the GPU is queued. Without this the clock would stop too early.
    if device == "mps":
        torch.mps.synchronize()


def train(u, nu, config, seed, device=None):
    """Fit a Stepper to u[run, time, x] and return it with a record of the run.

    Validation data plays no part here. The weights after the last epoch are
    the result, so nothing is selected inside a run.
    """
    device = device or default_device()
    fields = coarsen(u)
    runs, saves = fields.shape[0], fields.shape[1] - 1
    scale = float(np.sqrt(np.mean(np.diff(fields, axis=1) ** 2)))
    # Initial weights and batches are drawn on the CPU, so that a seed means the
    # same on every device and the global generator is left alone.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        stepper = Stepper(FNO(config.width, config.modes, config.layers), scale).to(device)
    shuffle = torch.Generator().manual_seed(seed)
    fields, viscosity = _tensor(fields, device), _tensor(nu, device)
    count = runs * saves
    steps = config.epochs * -(-count // BATCH)
    optimizer = torch.optim.Adam(stepper.parameters(), lr=config.rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    losses = []
    _wait(device)
    start = time.perf_counter()
    for _ in range(config.epochs):
        total = torch.zeros((), device=device)
        for pairs in torch.randperm(count, generator=shuffle).split(BATCH):
            run = (pairs // saves).to(device)
            step = (pairs % saves).to(device)
            loss = relative_loss(stepper(fields[run, step], viscosity[run]), fields[run, step + 1])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.detach() * len(pairs)
        losses.append(total / count)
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
        # JSON has no NaN. None marks an epoch in which training broke down.
        "loss_per_epoch": [x if np.isfinite(x) else None for x in history],
    }


def predict(stepper, initial, nu, saves=SAVES):
    """Fields u[run, time, x] from the initial fields alone, on their own grid."""
    device = stepper.scale.device
    u, viscosity = _tensor(coarsen(initial), device), _tensor(nu, device)
    states = [u]
    with torch.no_grad():
        for _ in range(saves):
            u = stepper(u, viscosity)
            states.append(u)
    rollout = torch.stack(states, dim=1).cpu().numpy().astype(float)
    return refine(rollout, initial.shape[-1])
