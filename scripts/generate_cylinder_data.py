"""Generate the cylinder datasets and compare them with the recorded manifest.

With --record, the manifest is written instead of compared.
"""

import argparse
import sys

from rom_benchmark.benchmark import SEED
from rom_benchmark.cylinder_data import MANIFEST, SPLITS, compare, describe, generate_split
from rom_benchmark.results import read_results, write_results

# Of the vorticity, which reaches about 30 at the wall. Far below the error of
# the solver, far above accumulated round-off.
TOLERANCE = 1e-7


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    record = parser.parse_args().record

    for name in SPLITS:
        generate_split(name)
        print(f"{name} done", flush=True)
    description = describe()
    if record:
        write_results(MANIFEST, description, seed=SEED)
        return 0

    failed = False
    for name, result in compare(description, read_results(MANIFEST)["data"]).items():
        ok = result["largest_difference"] < TOLERANCE
        failed |= not ok
        print(name, result, "ok" if ok else "FAILED")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
