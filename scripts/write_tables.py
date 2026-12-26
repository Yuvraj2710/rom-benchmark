"""Fill the tables in the docs from the results files."""

from rom_benchmark.results import REPO
from rom_benchmark.tables import linear_results_page

if __name__ == "__main__":
    page = REPO / "docs/linear_results.md"
    page.write_text(linear_results_page(page.read_text()))
