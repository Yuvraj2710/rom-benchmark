import subprocess

import numpy as np

from rom_benchmark.results import cpp_program


def test_python_reads_exactly_what_cpp_wrote(tmp_path):
    path = tmp_path / "fixture.npy"
    subprocess.run([cpp_program("npy_fixture"), path], check=True)

    limits = np.finfo(np.float64)
    expected = np.array(
        [[0.1, -0.0, limits.smallest_subnormal], [limits.max, 1.0 / 3.0, -np.inf]]
    )
    actual = np.load(path)
    assert actual.dtype == np.dtype("<f8")
    assert actual.shape == (2, 3)
    # Bytes, not values, so that the sign of zero counts.
    assert actual.tobytes() == expected.tobytes()
