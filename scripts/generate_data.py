"""Generate all datasets and compare them with the recorded manifest.

With --record, the manifest is written instead of compared.
"""

import argparse
import sys

from rom_benchmark.benchmark import SEED, SPLITS
from rom_benchmark.datasets import (
    DATA, MANIFEST, PLATFORM_TOLERANCE, compare, describe, generate_split,
)  # fmt: skip
from rom_benchmark.results import provenance, read_results, write_results


def same_platform(recorded):
    here = provenance(SEED)
    # The system version matters because it sets the math library.
    return here["cpp"] == recorded["cpp"] and all(
        here["hardware"][key] == recorded["hardware"][key] for key in ("system", "machine")
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    record = parser.parse_args().record

    for name in SPLITS:
        generate_split(name, DATA)
    description = describe()
    if record:
        write_results(MANIFEST, description, seed=SEED)
        return 0

    recorded = read_results(MANIFEST)
    strict = same_platform(recorded["provenance"])
    print("same platform and toolchain as recorded:", strict)
    failed = False
    for name, result in compare(description, recorded["data"]).items():
        ok = result["identical"] if strict else result["largest_difference"] < PLATFORM_TOLERANCE
        failed |= not ok
        print(f"{name}: identical {result['identical']}, "
              f"largest difference {result['largest_difference']:.1e}, {'ok' if ok else 'FAILED'}")  # fmt: skip
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
