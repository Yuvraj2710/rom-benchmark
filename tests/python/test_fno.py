import math

import pytest
import torch

from rom_benchmark.fno import FNO, SpectralConv, parameter_count


@pytest.fixture(autouse=True)
def double_precision():
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(torch.float32)


def grid(points):
    return torch.arange(points) * 2 * math.pi / points


def smooth(points):
    """Two channels with content up to mode 7."""
    x = grid(points)
    return torch.stack([0.3 + torch.sin(x) + 0.5 * torch.cos(7 * x), torch.cos(3 * x + 0.4)])


def direct(conv, v):
    """The layer as explicit sums over grid points and modes, without an FFT."""
    points = v.shape[-1]
    x = grid(points)
    out = torch.zeros(v.shape[0], conv.weight.shape[1], points)
    for k in range(conv.modes):
        real = (v * torch.cos(k * x)).mean(-1)
        imaginary = -(v * torch.sin(k * x)).mean(-1)
        a, b = conv.weight[:, :, k, 0], conv.weight[:, :, k, 1]
        c, d = real @ a - imaginary @ b, real @ b + imaginary @ a
        wave = c[..., None] * torch.cos(k * x) - d[..., None] * torch.sin(k * x)
        out += wave if k == 0 else 2 * wave
    return out


@pytest.mark.parametrize("points", [32, 33])
def test_spectral_layer_matches_direct_sums(points):
    conv = SpectralConv(3, 2, 9)
    v = torch.randn(4, 3, points)
    assert torch.allclose(conv(v), direct(conv, v), rtol=0, atol=1e-13)


def test_spectral_layer_can_represent_a_derivative():
    conv = SpectralConv(1, 1, 6)
    with torch.no_grad():
        conv.weight.zero_()
        conv.weight[0, 0, :, 1] = torch.arange(6.0)
    x = grid(32)
    result = conv((torch.sin(2 * x) + torch.cos(5 * x))[None, None])[0, 0]
    assert torch.allclose(result, 2 * torch.cos(2 * x) - 5 * torch.sin(5 * x), rtol=0, atol=1e-13)


def test_spectral_layer_is_the_same_operator_at_every_resolution():
    conv = SpectralConv(2, 3, 6)
    fine = conv(smooth(256)[None])
    assert torch.allclose(conv(smooth(32)[None]), fine[..., ::8], rtol=0, atol=1e-13)


def test_spectral_layer_rejects_grids_that_cannot_hold_its_modes():
    conv = SpectralConv(1, 1, 9)
    conv(torch.zeros(1, 1, 17))
    with pytest.raises(ValueError):
        conv(torch.zeros(1, 1, 16))


def test_network_converges_under_grid_refinement():
    # The activation creates high modes, which alias on a coarse grid. The
    # network is therefore consistent, not identical, across resolutions.
    model = FNO(8, 6, 3)
    nu = torch.tensor([0.05])
    with torch.no_grad():
        finest = model(smooth(1024)[:1], nu)
        errors = [
            (model(smooth(n)[:1], nu) - finest[..., :: 1024 // n]).abs().max() for n in (16, 32, 64)
        ]
    assert errors[1] < errors[0] / 10
    assert errors[2] < 1e-10


def test_network_commutes_with_shifts():
    model = FNO(8, 6, 3)
    u, nu = torch.randn(2, 32), torch.tensor([0.02, 0.1])
    shifted = model(u.roll(5, -1), nu)
    assert torch.allclose(shifted, model(u, nu).roll(5, -1), rtol=0, atol=1e-13)


def test_viscosity_changes_the_output_and_runs_do_not_mix():
    model = FNO(8, 6, 2)
    u = torch.randn(1, 32).expand(2, -1)
    both = model(u, torch.tensor([0.02, 0.1]))
    assert (both[0] - both[1]).abs().max() > 1e-4
    alone = model(u[:1], torch.tensor([0.1]))
    assert torch.allclose(both[1:], alone, rtol=0, atol=1e-13)


def test_gradients_match_finite_differences():
    model = FNO(3, 3, 2)
    u = torch.randn(1, 8, requires_grad=True)
    nu = torch.tensor([0.05], requires_grad=True)
    assert torch.autograd.gradcheck(model, (u, nu))
    weight = model.layers[0].spectral.weight
    loss = model(u, nu).square().sum()
    (gradient,) = torch.autograd.grad(loss, weight)
    step = 1e-6
    with torch.no_grad():
        weight[0, 1, 2, 1] += step
        up = model(u, nu).square().sum()
        weight[0, 1, 2, 1] -= 2 * step
        down = model(u, nu).square().sum()
    assert gradient[0, 1, 2, 1].item() == pytest.approx(
        ((up - down) / (2 * step)).item(), rel=1e-6, abs=1e-10
    )


@pytest.mark.parametrize("outputs", [1, 4])
def test_parameter_count(outputs):
    width, modes, layers = 8, 6, 3
    lift = 3 * width
    layer = 2 * width**2 * modes + width**2 + width
    head = 2 * width * (width + 1) + (2 * width + 1) * outputs
    assert parameter_count(FNO(width, modes, layers, outputs)) == lift + layers * layer + head
