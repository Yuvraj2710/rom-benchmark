"""Fill the tables in the docs from the results files."""

from rom_benchmark.comparison import comparison_page
from rom_benchmark.failure_tables import failures_page
from rom_benchmark.results import REPO
from rom_benchmark.tables import (
    coarse_page, cost_page, fno_page, fno_results_page, linear_results_page, operations_page,
)  # fmt: skip

if __name__ == "__main__":
    pages = {
        "linear_results.md": linear_results_page,
        "fno.md": fno_page,
        "fno_results.md": fno_results_page,
        "cost.md": cost_page,
        "coarse_solver.md": coarse_page,
        "operations.md": operations_page,
        "comparison.md": comparison_page,
        "failures.md": failures_page,
    }
    for name, fill in pages.items():
        page = REPO / "docs" / name
        page.write_text(fill(page.read_text()))
