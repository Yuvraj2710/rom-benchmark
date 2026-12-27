import numpy as np
import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

from rom_benchmark import operations
from rom_benchmark.burgers import grid
from rom_benchmark.dmd import fit
from rom_benchmark.fno import FNO
from rom_benchmark.galerkin import assemble
from rom_benchmark.pod import fourier_basis


def test_transform_of_a_small_power_of_two():
    assert operations.transform(8) == 60


def test_full_solver_counts_every_transform():
    # 3 saves of 2 steps with 4 stages of 2 transforms, and 4 saved fields.
    expected = 48 * operations.transform(16) + 4 * operations.transform(64)
    assert operations.full_solver(16, 2, 3, 64) == expected


def test_pod_galerkin_follows_from_the_operator_sizes():
    model = assemble(fourier_basis(64, 7))
    entries, pairs = model.quadratic.size, model.quadratic.shape[1]
    stages = 4 * 3 * 2
    states = 3 + 1  # with the initial field
    expected = stages * (pairs + 2 * entries) + 2 * model.basis.size * (1 + states)
    assert operations.pod_galerkin(7, 2, 3, 64) == expected


def test_dmd_follows_from_the_mode_matrix():
    x = grid(32)
    run = np.array([0.9**n * np.sin(x) + 0.5**n * np.cos(2 * x) for n in range(6)])
    assert operations.dmd_forecast(2, 5, 32) == 8 * 5 * fit(run, 2).modes.size


@pytest.mark.parametrize("shape", [(6, 5, 3, 32), (4, 9, 2, 64), (4, 9, 2, 64, 3)])
def test_fno_products_agree_with_the_counter_of_torch(shape):
    width, modes, layers, points, *outputs = shape
    with FlopCounterMode(display=False) as counter, torch.no_grad():
        FNO(width, modes, layers, *outputs)(torch.zeros(1, points), torch.tensor([0.05]))
    counts = {str(op): n for op, n in counter.get_flop_counts()["Global"].items()}
    real = sum(n for op, n in counts.items() if "conv" in op)
    # The counter treats complex numbers as real ones: 2 operations instead of 8.
    spectral = 4 * sum(n for op, n in counts.items() if "conv" not in op)
    transforms = layers * 2 * width * operations.transform(points)
    assert operations.fno_step(*shape) == pytest.approx(real + spectral + transforms)


def test_fno_with_several_times_per_call_needs_fewer_calls():
    one, four = (operations.fno(6, 5, 3, 32, 10, 64, outputs) for outputs in (1, 4))
    saved = 10 * operations.fno_step(6, 5, 3, 32) - 3 * operations.fno_step(6, 5, 3, 32, 4)
    assert one - four == saved > 0
