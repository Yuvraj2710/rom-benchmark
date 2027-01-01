"""Every generated page, and the check that the committed ones are current."""

from rom_benchmark.comparison import (
    PERSISTENCE, TASKS, collect, comparison_page, typical,
)  # fmt: skip
from rom_benchmark.correction_tables import learned_correction_page
from rom_benchmark import cylinder_comparison, cylinder_retest, cylinder_tables
from rom_benchmark.cylinder_verification import cylinder_solver_page
from rom_benchmark.failure_tables import failures_page
from rom_benchmark.improved_fno import improved_fno_page
from rom_benchmark.local_tables import local_bases_page
from rom_benchmark.results import REPO
from rom_benchmark.retest import retest_page
from rom_benchmark.tables import (
    _coarse_seconds, _range, coarse_page, cost_page, cost_summary, fno_page, fno_results_page,
    linear_results_page, load_costs, operations_page, replace_block,
    training_size_page,
)  # fmt: skip


def headline_table():
    """Typical error on every task and time per run, for the front page."""
    table, config = collect()
    costs = load_costs()
    summaries = [cost_summary(cost["data"]) for cost in costs]
    times = {
        "POD-Galerkin": [s["online"] for s in summaries],
        "FNO": [s["fno"] for s in summaries],
        "Coarse solver": [_coarse_seconds(cost, config) for cost in costs],
    }
    lines = [
        "| Method | " + " | ".join(TASKS.values()) + " | Time per run |",
        "|---" * (len(TASKS) + 2) + "|",
    ]
    order = [m for m in max(table.values(), key=len) if m != PERSISTENCE]
    for method in order:
        cells = [
            f"{typical(rows[method], 'relative_l2'):.1e}" if method in rows else "not possible"
            for rows in table.values()
        ]
        if method in times:
            milliseconds = [1e3 * t for t in times[method]]
            time = _range(milliseconds, ".0f" if min(milliseconds) >= 10 else ".1f") + " ms"
        else:
            time = "needs the run up to T"
        name = f"Full solver, {config['points']} points" if method == "Coarse solver" else method
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {time} |")
    return "\n".join(lines)


def readme(text):
    text = replace_block(text, "headline", headline_table())
    text = replace_block(text, "cylinder headline", cylinder_comparison.headline_table())
    return replace_block(text, "cylinder retest", cylinder_retest.headline())


PAGES = {
    "README.md": readme,
    "docs/linear_results.md": linear_results_page,
    "docs/fno.md": fno_page,
    "docs/fno_results.md": fno_results_page,
    "docs/cost.md": cost_page,
    "docs/coarse_solver.md": coarse_page,
    "docs/operations.md": operations_page,
    "docs/comparison.md": comparison_page,
    "docs/failures.md": failures_page,
    "docs/retest.md": retest_page,
    "docs/training_size.md": training_size_page,
    "docs/improved_fno.md": improved_fno_page,
    "docs/local_bases.md": local_bases_page,
    "docs/learned_correction.md": learned_correction_page,
    "docs/cylinder_solver.md": cylinder_solver_page,
    "docs/cylinder_datasets.md": cylinder_tables.datasets_page,
    "docs/cylinder_coarse.md": cylinder_tables.coarse_page,
    "docs/cylinder_linear.md": cylinder_tables.linear_page,
    "docs/cylinder_fno.md": cylinder_tables.fno_page,
    "docs/cylinder_comparison.md": cylinder_comparison.cylinder_comparison_page,
    "docs/cylinder_retest.md": cylinder_retest.retest_page,
}


def write_pages(folder=REPO):
    for name, fill in PAGES.items():
        page = folder / name
        page.write_text(fill(page.read_text()))


def stale_pages(folder=REPO):
    """Pages whose tables differ from what the results files give."""
    texts = {name: (folder / name).read_text() for name in PAGES}
    return [name for name, fill in PAGES.items() if fill(texts[name]) != texts[name]]
