"""Fill the tables in the docs from the results files."""

from rom_benchmark.results import REPO
from rom_benchmark.tables import fno_page, linear_results_page

if __name__ == "__main__":
    for name, fill in {"linear_results.md": linear_results_page, "fno.md": fno_page}.items():
        page = REPO / "docs" / name
        page.write_text(fill(page.read_text()))
