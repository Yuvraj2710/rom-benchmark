"""The Fourier neural operator in one dimension.

Follows Li, Kovachki, Azizzadenesheli, Liu, Bhattacharya, Stuart and Anandkumar,
"Fourier Neural Operator for Parametric Partial Differential Equations" (2020).
docs/fno.md lists where this version differs.
"""

import torch
from torch import nn

from rom_benchmark.benchmark import SPLITS


class SpectralConv(nn.Module):
    """Multiplies the lowest Fourier modes by learned matrices and drops the rest."""

    def __init__(self, inputs, outputs, modes):
        super().__init__()
        self.modes = modes
        # Real and imaginary parts are stored apart because optimizers and
        # devices support real parameters more reliably than complex ones.
        self.weight = nn.Parameter(torch.randn(inputs, outputs, modes, 2) / (inputs * outputs))

    def forward(self, v):
        """v has shape (batch, channels, points), on an equidistant periodic grid."""
        points = v.shape[-1]
        # The Nyquist mode has no imaginary part on the grid, so it would act
        # differently at every resolution.
        if 2 * (self.modes - 1) >= points:
            raise ValueError(f"{self.modes} modes need more than {2 * (self.modes - 1)} points")
        # "forward" scaling makes a coefficient independent of the grid.
        low = torch.fft.rfft(v, norm="forward")[..., : self.modes]
        product = torch.einsum("bik,iok->bok", low, torch.view_as_complex(self.weight))
        return torch.fft.irfft(product, n=points, norm="forward")


class Layer(nn.Module):
    def __init__(self, width, modes):
        super().__init__()
        self.spectral = SpectralConv(width, width, modes)
        self.pointwise = nn.Conv1d(width, width, 1)

    def forward(self, v):
        return self.spectral(v) + self.pointwise(v)


class FNO(nn.Module):
    """Maps a field and its viscosity to one or more fields on the same grid."""

    def __init__(self, width, modes, layers, outputs=1):
        super().__init__()
        self.lift = nn.Conv1d(2, width, 1)
        self.layers = nn.ModuleList(Layer(width, modes) for _ in range(layers))
        self.head = nn.Sequential(
            nn.Conv1d(width, 2 * width, 1), nn.GELU(), nn.Conv1d(2 * width, outputs, 1)
        )

    def forward(self, u, nu):
        """u[batch, x] and nu[batch] give fields [batch, output, x]."""
        low, high = SPLITS["train"]["nu"]
        scaled = (2 * nu - low - high) / (high - low)  # training range to [-1, 1]
        v = self.lift(torch.stack([u, scaled[:, None].expand_as(u)], dim=1))
        for i, layer in enumerate(self.layers):
            v = layer(v)
            if i < len(self.layers) - 1:
                v = nn.functional.gelu(v)
        return self.head(v)


def parameter_count(model):
    """Number of real parameters. A complex weight counts as two."""
    return sum(p.numel() for p in model.parameters())
