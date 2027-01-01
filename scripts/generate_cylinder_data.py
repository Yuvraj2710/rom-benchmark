"""Generate the cylinder datasets and compare them with the recorded manifest.

With --record, the manifest is written instead of compared. With --new, only the
test splits made after v1.2.0 are generated, which have a manifest of their own.
"""

import argparse
import sys

from rom_benchmark.benchmark import SEED
from rom_benchmark.cylinder_data import (
    FIRST, MANIFEST, NEW, NEW_MANIFEST, compare, describe, generate_split,
)  # fmt: skip
from rom_benchmark.results import read_results, write_results

# Of the vorticity, which reaches about 30 at the wall. Far below the error of
# the solver, far above accumulated round-off.
TOLERANCE = 1e-7


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--new", action="store_true")
    options = parser.parse_args()
    names, manifest = (NEW, NEW_MANIFEST) if options.new else (FIRST, MANIFEST)

    for name in names:
        generate_split(name)
        print(f"{name} done", flush=True)
    description = describe(names=names)
    if options.record:
        write_results(manifest, description, seed=SEED)
        return 0

    failed = False
    for name, result in compare(description, read_results(manifest)["data"]).items():
        ok = result["largest_difference"] < TOLERANCE
        failed |= not ok
        print(name, result, "ok" if ok else "FAILED")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
