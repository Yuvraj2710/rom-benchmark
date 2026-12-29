"""The Fourier neural operator on the polar grid of the cylinder flow, and its training.

docs/cylinder_fno.md explains the choices.
"""

import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from rom_benchmark.cylinder import Grid
from rom_benchmark.cylinder_data import SAVES, STORED
from rom_benchmark.cylinder_design import TRAINED
from rom_benchmark.cylinder_fields import Flow, move, to_modes
from rom_benchmark.fno import parameter_count
from rom_benchmark.training import default_device

GRID = Grid(96, 94)
# Rows of zeros beyond the outer edge, because the radius is not periodic.
PADDING = 10
BATCH = 16


@dataclass(frozen=True)
class Config:
    width: int
    modes: int  # wavenumbers in the angle
    radial_modes: int
    layers: int
    rate: float
    epochs: int
    saves_per_call: int = 5  # saved times that one call predicts
    calls_per_example: int = 1  # length of the rollouts in training


class SpectralConv(nn.Module):
    """Multiplies the lowest modes of both directions by learned matrices."""

    def __init__(self, inputs, outputs, modes, radial_modes):
        super().__init__()
        self.modes, self.radial_modes = modes, radial_modes
        shape = (2 * radial_modes - 1, modes, inputs, outputs, 2)
        self.weight = nn.Parameter(torch.randn(shape) / (inputs * outputs) ** 0.5 / inputs**0.5)

    def forward(self, v):
        """v has the shape (batch, channels, rings, angles)."""
        rings, angles = v.shape[-2:]
        n = self.radial_modes
        spectrum = torch.fft.rfft2(v, norm="forward")
        low = torch.cat([spectrum[:, :, :n, : self.modes], spectrum[:, :, rings - n + 1 :, : self.modes]], 2)
        product = torch.einsum("bixy,xyio->boxy", low, torch.view_as_complex(self.weight))
        gap = product.new_zeros(*product.shape[:2], rings - 2 * n + 1, self.modes)
        product = torch.cat([product[:, :, :n], gap, product[:, :, n:]], 2)
        empty = product.new_zeros(*product.shape[:3], angles // 2 + 1 - self.modes)
        return torch.fft.irfft2(torch.cat([product, empty], 3), s=(rings, angles), norm="forward")


class Layer(nn.Module):
    def __init__(self, width, modes, radial_modes):
        super().__init__()
        self.spectral = SpectralConv(width, width, modes, radial_modes)
        self.pointwise = nn.Conv2d(width, width, 1)

    def forward(self, v):
        return self.spectral(v) + self.pointwise(v)


class Stepper(nn.Module):
    """Adds learned changes to the vorticity, one for each saved time that a call predicts."""

    def __init__(self, config, mean, size, change):
        """mean [ring, angle], size [ring] and change [saved time, ring] scale the fields."""
        super().__init__()
        self.lift = nn.Conv2d(5, config.width, 1)
        self.layers = nn.ModuleList(
            Layer(config.width, config.modes, config.radial_modes) for _ in range(config.layers)
        )
        self.head = nn.Sequential(
            nn.Conv2d(config.width, 2 * config.width, 1), nn.GELU(),
            nn.Conv2d(2 * config.width, config.saves_per_call, 1),
        )  # fmt: skip
        angle = 2 * np.pi * np.arange(GRID.angles) / GRID.angles
        # The stream comes from one side, so the angle itself matters.
        place = np.broadcast_arrays(
            np.cos(angle), np.sin(angle), np.linspace(-1, 1, GRID.rings)[:, None]
        )
        for name, value in {
            "mean": mean, "size": np.reshape(size, (-1, 1)), "change": np.asarray(change)[..., None],
            "place": np.stack(place),
        }.items():  # fmt: skip
            self.register_buffer(name, torch.tensor(value, dtype=torch.float32))

    def forward(self, w, reynolds):
        """w [batch, ring, angle] and reynolds [batch] give [batch, saved time, ring, angle]."""
        low, high = TRAINED
        number = ((2 * reynolds - low - high) / (high - low))[:, None, None, None]
        v = torch.cat([
            ((w - self.mean) / self.size)[:, None],
            self.place.expand(len(w), -1, -1, -1), number.expand(-1, 1, *w.shape[1:]),
        ], 1)  # fmt: skip
        v = nn.functional.pad(self.lift(v), (0, 0, 0, PADDING))
        for i, layer in enumerate(self.layers):
            v = layer(v)
            if i < len(self.layers) - 1:
                v = nn.functional.gelu(v)
        return w[:, None] + self.change * self.head(v[:, :, : GRID.rings])


def roll(stepper, w, reynolds, calls):
    """Fields [batch, saved time, ring, angle], each call starting from the last field."""
    fields = []
    for _ in range(calls):
        fields.append(stepper(w, reynolds))
        w = fields[-1][:, -1]
    return torch.cat(fields, 1)


class VelocityNorm(nn.Module):
    """L2 norm of the velocity that belongs to a vorticity field."""

    def __init__(self):
        super().__init__()
        # The whole domain counts. Otherwise the network would be free to let
        # the damped part of the wake drift away.
        factors = Flow(Grid(GRID.angles, GRID.rings, GRID.outer, GRID.outer)).energy_factors
        self.register_buffer("factors", torch.tensor(factors[:-1], dtype=torch.float32))

    def forward(self, w):
        modes = torch.view_as_real(torch.fft.rfft(w, norm="forward")[..., :-1])
        scaled = torch.einsum("mij,...jmc->...imc", self.factors, modes)
        return scaled.square().sum((-3, -2, -1)).sqrt()


def loss_of(stepper, norm, predicted, targets, scale):
    """Relative errors of velocity and vorticity, averaged over the batch and the saved times.

    The velocity is what the benchmark measures, but small structures of the
    vorticity hardly change it. Without the second term they grow from call to
    call until the prediction blows up.
    """
    error = predicted - targets
    vorticity = (error / stepper.size).square().mean((-2, -1)).sqrt()
    return (norm(error) / scale[:, None]).mean() + vorticity.mean()


def coarsen(fields):
    return move(fields, STORED, GRID)


def _wait(device):
    if device == "mps":
        torch.mps.synchronize()


def train(fields, reynolds, config, seed, device=None, steps=None):
    """Fit a Stepper to vorticity [run, saved time, ring, angle] on GRID.

    Validation data plays no part, and the weights after the last epoch are the result.
    """
    device = device or default_device()
    runs, count = fields.shape[:2]
    ahead = config.saves_per_call
    change = [np.sqrt(np.mean((fields[:, k:] - fields[:, :-k]) ** 2, axis=(0, 1, 3))) for k in range(1, ahead + 1)]
    mean = fields.mean(axis=(0, 1))
    size = np.sqrt(np.mean((fields - mean) ** 2, axis=(0, 1, 3)))
    # The damped wake is almost zero at the outer edge, and exactly zero on the last ring.
    size = np.maximum(size, 0.01 * np.max(size))
    # Every run has the same weight in the loss, however strong its shedding is.
    late = fields[:, count // 2 + 1 :]
    flow = Flow(GRID)
    scale = [np.sqrt(np.mean(flow.norm(to_modes(run - run.mean(axis=0))) ** 2)) for run in late]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        stepper = Stepper(config, mean, size, change).to(device)
    norm = VelocityNorm().to(device)
    shuffle = torch.Generator().manual_seed(seed)
    data, number, scale = (
        torch.tensor(np.asarray(a), dtype=torch.float32, device=device) for a in (fields, reynolds, scale)
    )
    reach = ahead * config.calls_per_example
    starts = count - reach
    total = steps or config.epochs * -(-runs * starts // BATCH)
    offsets = torch.arange(1, reach + 1, device=device)
    optimizer = torch.optim.Adam(stepper.parameters(), lr=config.rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, total)
    losses, done = [], 0
    _wait(device)
    begin = time.perf_counter()
    while done < total:
        batches = torch.randperm(runs * starts, generator=shuffle).split(BATCH)[: total - done]
        summed = torch.zeros((), device=device)
        for pairs in batches:
            run, first = (pairs // starts).to(device), (pairs % starts).to(device)
            targets = data[run[:, None], first[:, None] + offsets]
            predicted = roll(stepper, data[run, first], number[run], config.calls_per_example)
            loss = loss_of(stepper, norm, predicted, targets, scale[run])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            summed += loss.detach() * len(pairs)
        losses.append(summed / sum(len(pairs) for pairs in batches))
        done += len(batches)
    _wait(device)
    seconds = time.perf_counter() - begin
    history = torch.stack(losses).cpu().tolist()
    return stepper, {
        "config": asdict(config), "seed": seed, "device": device,
        "parameters": parameter_count(stepper), "optimizer_steps": total, "seconds": seconds,
        # JSON has no NaN. None marks an epoch in which training broke down.
        "loss_per_epoch": [x if np.isfinite(x) else None for x in history],
    }  # fmt: skip


def predict(stepper, initial, reynolds, saves=SAVES):
    """Vorticity [run, saved time, ring, angle] on GRID from fields on GRID."""
    device = stepper.size.device
    w, number = (torch.tensor(np.asarray(a), dtype=torch.float32, device=device) for a in (initial, reynolds))
    calls = -(-saves // len(stepper.change))
    with torch.no_grad():
        later = roll(stepper, w, number, calls)[:, :saves]
    return torch.cat([w[:, None], later], 1).cpu().numpy().astype(float)
