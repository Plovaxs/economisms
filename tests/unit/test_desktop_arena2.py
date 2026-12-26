"""The second arena's sections for the desktop window, built from its committed files."""

from __future__ import annotations

import json
from pathlib import Path

from prometheus.desktop import arena2


def _hypotheses() -> dict[str, object]:
    def one(problem: str, decision: str, rel: float) -> dict[str, object]:
        return {
            "problem": problem,
            "model": "lstm",
            "against": "lightgbm",
            "roles": "D300 against C300",
            "relative_difference": rel,
            "difference": rel * 0.5,
            "margin": 0.01,  # reference loss 0.5
            "interval90_low": -0.02,
            "interval90_high": 0.01,
            "p_holm": 0.4,
            "decision": decision,
            "written_expectation": "not better",
        }

    return {
        "hypotheses": {
            "L10": one("n1_inflation", "unknown", 0.0),
            "L2": one("n2_volatility", "inconclusive", -0.01),
            "L1": one("n1_inflation", "worse", 0.05),
        }
    }


def _root(tmp_path: Path, *, champions: bool = True, results: bool = False) -> Path:
    root = tmp_path / "arena_v2"
    (root / "manifests").mkdir(parents=True)
    (root / "figures").mkdir()
    (root / "results").mkdir()
    if champions:
        (root / "manifests" / "champions.json").write_text(
            json.dumps({"n1_inflation": {"C": "random_forest", "D": "tft", "H": "hybrid_cnn"}})
        )
        (root / "manifests" / "champions_large.json").write_text(
            json.dumps({"panels": {"n1_inflation": {"C300": "sarima", "D300": "dilated_cnn"}}})
        )
    if results:
        (root / "results" / "large_results.json").write_text(json.dumps(_hypotheses()))
    (root / "METHODOLOGY.md").write_text("# Method\n", encoding="utf-8")
    (root / "figures" / "pareto_front.png").write_bytes(b"\x89PNG")
    return root


def test_sections_come_from_the_files(tmp_path: Path) -> None:
    found = arena2.load(_root(tmp_path))
    assert found.available and not found.track_l_reported
    keys = [s.key for s in found.sections]
    assert keys == [
        "champions",
        "track_l",
        "selection",
        "monitor",
        "doc:METHODOLOGY.md",
        "figure:pareto_front.png",
    ]
    assert "No assignment manifest" in found.get("selection").markdown
    assert "No search plan" in found.get("monitor").markdown
    champions = found.get("champions").markdown
    assert "| n1_inflation | random_forest | tft | hybrid_cnn | — |" in champions
    assert "| n1_inflation | sarima | — | dilated_cnn | — | — |" in champions
    assert "Not reported yet" in found.get("track_l").markdown
    figure = found.get("figure:pareto_front.png")
    assert figure.kind == "figure" and figure.label == "Figure: pareto front"


def test_track_l_hypotheses_are_shown_in_order_with_their_decisions(tmp_path: Path) -> None:
    found = arena2.load(_root(tmp_path, results=True))
    assert found.track_l_reported
    text = found.get("track_l").markdown
    assert text.index("| L1 |") < text.index("| L2 |") < text.index("| L10 |")
    assert "| L1 | n1_inflation | lstm against lightgbm (D300 against C300) | +5.0% |" in text
    assert "-4.0% to +2.0%" in text  # interval over the reference loss 0.5
    assert "inconclusive (neither shown)" in text and "| unknown |" in text
    assert "- **L1**: not better" in text


def test_missing_files_are_said_not_invented(tmp_path: Path) -> None:
    root = _root(tmp_path, champions=False)
    (root / "manifests" / "champions.json").write_text("{not json")
    found = arena2.load(root)
    text = found.get("champions").markdown
    assert "Not found in this checkout." in text
    assert "Track L champions have not been committed yet." in text
    assert not arena2.load(tmp_path / "nowhere").available
    assert arena2.track_l_markdown({"hypotheses": {"L1": {"decision": "better"}}})[1]


def test_get_refuses_an_unknown_key(tmp_path: Path) -> None:
    found = arena2.load(_root(tmp_path))
    try:
        found.get("nothing")
    except KeyError:
        return
    raise AssertionError("no KeyError")


def test_the_committed_arena_loads() -> None:
    found = arena2.load()
    assert found.available
    assert "Track L" in found.get("champions").markdown
    assert any(s.kind == "figure" for s in found.sections)


def test_the_model_selection_sections_read_their_own_folders(tmp_path: Path) -> None:
    root = _root(tmp_path)
    chosen = tmp_path / "model_selection"
    chosen.mkdir()
    manifest = {
        "active": "1",
        "history": [],
        "versions": {"1": {"detail": "d.json", "assignments": {}}},
    }
    (chosen / "assignments.json").write_text(json.dumps(manifest))
    (chosen / "MODEL_TAXONOMY.md").write_text("# Taxonomy\n", encoding="utf-8")
    (root / "manifests" / "large_plan.json").write_text(json.dumps({"jobs": []}))
    found = arena2.load(root)
    keys = [s.key for s in found.sections]
    assert keys[2:5] == ["selection", "doc:MODEL_TAXONOMY.md", "monitor"]
    assert "from version 1 of the assignments" in found.get("selection").markdown
    assert "| 0 | 0 | 0 | 0 | 0 |" in found.get("monitor").markdown
