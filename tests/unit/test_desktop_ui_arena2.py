# ruff: noqa: E402
"""The Arena v2 page: it lists the sections the loader built and shows text or a figure."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.unit import desktop_ui_support as support

support.require_qt()

from prometheus.desktop.arena2 import Arena2, Section
from prometheus.desktop.ui.pages.arena2 import Arena2Page

REPO_FIGURE = next(
    (Path(__file__).resolve().parents[2] / "docs" / "arena_v2" / "figures").glob("*.png")
)


def _arena(tmp_path: Path, reported: bool = False) -> Arena2:
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"not a png")
    return Arena2(
        True,
        (
            Section("champions", "Champions", "markdown", "## Champions\n\n| a | b |\n|---|---|"),
            Section("figure:x.png", "Figure: x", "figure", path=REPO_FIGURE),
            Section("figure:broken.png", "Figure: broken", "figure", path=broken),
        ),
        reported,
    )


@pytest.fixture()
def page(qapp: Any, tmp_path: Path) -> Any:
    widget = Arena2Page(_arena(tmp_path))
    widget.resize(1100, 700)
    widget.show()
    support.settle()
    yield widget
    widget.close()
    widget.deleteLater()
    support.settle()


def test_sections_text_and_figures(page: Arena2Page) -> None:
    assert page.entries() == ["champions", "figure:x.png", "figure:broken.png"]
    assert page.views.currentIndex() == 0
    assert "Champions" in page.browser.toPlainText()
    assert page.status.text() == "Track L hypotheses: not reported yet"
    page.select("figure:x.png")
    support.settle()
    assert page.views.currentIndex() == 1 and not page.picture.pixmap().isNull()
    page.select("figure:broken.png")
    support.settle()
    assert page.picture.text() == "The figure could not be read."
    page.select("champions")
    assert page.views.currentIndex() == 0
    with pytest.raises(KeyError):
        page.select("nothing")


def test_reported_and_unavailable_states(qapp: Any, tmp_path: Path) -> None:
    reported = Arena2Page(_arena(tmp_path, reported=True))
    assert reported.status.text() == "Track L hypotheses: reported"
    missing = Arena2Page(Arena2(False, (), False))
    assert "Nothing is invented" in missing.unavailable.text()
    assert missing.entries() == []
    for widget in (reported, missing):
        widget.close()
        widget.deleteLater()
    support.settle()


def test_the_committed_arena_page_builds(qapp: Any) -> None:
    widget = Arena2Page()
    assert "champions" in widget.entries() and "track_l" in widget.entries()
    widget.close()
    widget.deleteLater()
    support.settle()
