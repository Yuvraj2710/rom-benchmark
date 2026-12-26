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

The dataset layout (file names, axes and manifest) will be added here together with the solver.

## Results

Results files are JSON with two keys. `data` holds the numbers. `provenance` holds the seed, git tree hash and whether the source had uncommitted changes, Python and library versions, C++ compiler, flags and Eigen version, and hardware. `git log --format="%H %T"` lists the commit for each tree. A library that is not installed is recorded as `null`. The hostname is not recorded.

NaN and infinity are refused. A run that diverged is recorded as an explicit status.
