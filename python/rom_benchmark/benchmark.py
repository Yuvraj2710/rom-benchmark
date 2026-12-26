"""Fixed settings of the benchmark. docs/datasets.md explains each choice."""

SEED = 2026
T = 2.0  # training horizon; every run continues to 2T
POINTS = 2048
DT = 2e-3
STORED_POINTS = 1024
SAVE_EVERY = 0.02

# Field streams: runs with the same stream and index start from the same field.
# Both test splits share one, so that they differ in viscosity alone.
SPLITS = {
    "train": {"count": 256, "nu": (0.02, 0.10), "field_split": 0},
    "validation": {"count": 32, "nu": (0.02, 0.10), "field_split": 1},
    "test_interpolation": {"count": 64, "nu": (0.02, 0.10), "field_split": 2},
    "test_extrapolation": {"count": 64, "nu": (0.01, 0.02), "field_split": 2},
}
