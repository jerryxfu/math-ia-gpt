"""experiments/readme.py: README.md is generated from its template and the committed result files."""

from __future__ import annotations

import pytest
from experiments import readme


def test_render_fills_every_placeholder_and_refuses_unknown_ones():
    assert readme.render("a {{x}} b", {"x": "1"}).endswith("a 1 b")
    with pytest.raises(KeyError):
        readme.render("{{missing}}", {})


def test_readme_is_up_to_date_with_the_result_files():
    """Every number in README.md comes from experiments/results/: run `make readme` after a change."""
    expected = readme.render(readme.TEMPLATE.read_text(encoding="utf-8"), readme.numbers())
    assert readme.README.read_text(encoding="utf-8") == expected
