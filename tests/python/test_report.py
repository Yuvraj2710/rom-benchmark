import shutil
import sys

import pytest

from rom_benchmark.plotting import FIGURES
from rom_benchmark.report import PAGES, stale_pages, write_pages
from rom_benchmark.results import REPO

sys.path.insert(0, str(REPO / "scripts"))
from build_report import stale_figures  # noqa: E402  (scripts/ is not a package)


@pytest.fixture
def pages(tmp_path):
    (tmp_path / "docs").mkdir()
    for name in PAGES:
        shutil.copy(REPO / name, tmp_path / name)
    return tmp_path


def test_committed_pages_match_the_results():
    assert stale_pages() == []


def test_an_edited_number_is_found_and_repaired(pages):
    readme = pages / "README.md"
    text = readme.read_text()
    readme.write_text(text.replace("8.4e-05", "8.3e-05", 1))
    assert stale_pages(pages) == ["README.md"]
    write_pages(pages)
    assert readme.read_text() == text


def test_every_page_with_a_generated_block_is_checked():
    marked = [p for p in [REPO / "README.md", *REPO.glob("docs/*.md")] if "<!-- begin" in p.read_text()]
    assert {str(p.relative_to(REPO)) for p in marked} == set(PAGES)


def test_changed_missing_and_unknown_figures_are_found(tmp_path):
    folder = tmp_path / "figures"
    shutil.copytree(FIGURES, folder)
    # Same size and style, but other data.
    shutil.copy(folder / "linear_error_against_time.png", folder / "linear_error_against_rank.png")
    (folder / "comparison.png").unlink()
    shutil.copy(folder / "worst_cases.png", folder / "old.png")
    assert stale_figures(folder) == ["comparison.png", "linear_error_against_rank.png", "old.png"]
