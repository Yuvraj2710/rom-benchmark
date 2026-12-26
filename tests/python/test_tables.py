import pytest

from rom_benchmark.results import REPO
from rom_benchmark.tables import linear_results_page, replace_block


def test_committed_page_matches_the_results():
    text = (REPO / "docs/linear_results.md").read_text()
    assert linear_results_page(text) == text


def test_block_is_replaced_and_must_exist():
    text = "a\n<!-- begin x -->\nold\n<!-- end x -->\nb"
    assert replace_block(text, "x", "new") == "a\n<!-- begin x -->\nnew\n<!-- end x -->\nb"
    with pytest.raises(ValueError):
        replace_block(text, "y", "new")
