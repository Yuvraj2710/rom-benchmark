# Data format

C++ and Python exchange arrays as NumPy `.npy` files.

## Arrays

| Property | Value |
|---|---|
| Format version | 1.0 |
| Type | `<f8`: IEEE 754 double precision, little-endian |
| Order | C (row-major), so one row is contiguous |
| Dimensions | 2 |

C++ uses `rom::write_npy` and `rom::read_npy`, and Python uses `numpy.save` and `numpy.load`. The C++ reader refuses anything that does not match the table. A test checks that the bytes of every value survive, including negative zero, the smallest subnormal number and infinity.

The files hold no timestamps or paths, so equal arrays give equal files and checksums are meaningful.

## Datasets

Each split has two files in `data/`:

| File | Shape | Content |
|---|---|---|
| `<split>.npy` | (runs x times, points) | Velocity u. Row `run * times + i` is the snapshot of `run` at time `i * SAVE_EVERY`, starting at 0. |
| `<split>_nu.npy` | (1, runs) | Viscosity of each run |

Column j is the grid point x = 2 pi j / points. The solver uses a finer grid, and the files keep every second point of it. `rom_benchmark.datasets.load_split` returns the velocity as (run, time, point). The splits are described in [datasets.md](datasets.md).

The cylinder flow has the files `cylinder_<split>.npy` and `cylinder_<split>_re.npy`. They are written and read by Python alone, so they keep all their dimensions: vorticity by (run, time, ring, angle), and one Reynolds number per run. They are described in [cylinder_datasets.md](cylinder_datasets.md).

## Results

Results files are JSON with two keys. `data` holds the numbers. `provenance` holds the seed, git tree hash and whether the source had uncommitted changes, Python and library versions, C++ compiler, flags and Eigen version, and hardware. `git log --format="%H %T"` lists the commit for each tree. A library that is not installed is recorded as `null`. The hostname is not recorded.

NaN and infinity are refused. A run that diverged is recorded as an explicit status.
