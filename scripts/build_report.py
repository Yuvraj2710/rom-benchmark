"""Rebuild every table and figure from the results files.

With --check, nothing is written. The command then fails if a committed table
or figure differs from what the results files give.
"""

import argparse
import shutil
import sys
import tempfile
from importlib import import_module
from pathlib import Path

from matplotlib.testing.compare import compare_images

from rom_benchmark.plotting import FIGURES
from rom_benchmark.report import stale_pages, write_pages

# Root mean square difference of the pixel values, from 0 to 255. Text and
# lines can differ slightly between platforms. Moving one point of a logarithmic
# plot by 5% exceeds this. Smaller changes are left to the tables, which must
# match exactly.
TOLERANCE = 1.0


def draw_figures(folder):
    for script in sorted(Path(__file__).parent.glob("plot_*.py")):
        import_module(script.stem).main(folder)


def stale_figures(committed=FIGURES):
    """Names of figures that differ, are missing, or are drawn by no script."""
    with tempfile.TemporaryDirectory() as name:
        new, old = Path(name, "new"), Path(name, "old")
        new.mkdir()
        draw_figures(new)
        # The comparison leaves files next to its input.
        shutil.copytree(committed, old)
        drawn, present = ({p.name for p in folder.glob("*.png")} for folder in (new, old))
        different = [
            figure for figure in drawn & present
            if compare_images(str(old / figure), str(new / figure), TOLERANCE)
        ]  # fmt: skip
        return sorted([*different, *(drawn ^ present)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    if not parser.parse_args().check:
        write_pages()
        draw_figures(FIGURES)
        return 0
    stale = [*stale_pages(), *(f"docs/figures/{name}" for name in stale_figures())]
    for name in stale:
        print(f"{name} does not match the results files")
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main())
