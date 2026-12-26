"""The thesis tables and figure that need a test result, on synthetic result files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from prometheus.selection import thesisresults as tr


def _hypothesis(problem: str, roles: str, relative: float, decision: str) -> dict[str, Any]:
    reference = 0.5
    return {
        "difference": relative * reference,
        "relative_difference": relative,
        "interval90_low": (relative - 0.01) * reference,
        "interval90_high": (relative + 0.01) * reference,
        "p_holm": 0.4,
        "decision": decision,
        "problem": problem,
        "model": "lstm",
        "against": "lightgbm",
        "roles": roles,
        "written_expectation": "not better",
    }


@pytest.fixture
def large() -> dict[str, Any]:
    return {
        "hypotheses": {
            "L2": _hypothesis("n2_volatility", "H300 against K300", 0.005, "equivalent"),
            "L1": _hypothesis("n1_inflation", "D300 against C300", 0.06, "inconclusive"),
            "L10": _hypothesis("n3_return", "D300 against C300", 0.0, "worse"),
        },
        "change_from_track_b": {
            "n1_inflation": {
                "lstm": {"test_loss_30": 1.0, "test_loss_300": 0.9, "exceeds_seed_spread": True},
                "gru": {"test_loss_30": 1.0, "test_loss_300": 1.2, "exceeds_seed_spread": True},
                "ridge": {"test_loss_30": 1.0, "test_loss_300": 1.0, "exceeds_seed_spread": False},
            }
        },
    }


def _entry(champion: str, status: str) -> dict[str, Any]:
    return {"champion": champion, "status": status}


def _detail(problem: str, champion: str, basic: str, against: dict[str, Any] | None) -> Any:
    row: dict[str, Any] = {"problem": problem, "champion": champion, "basic_rule": basic}
    if against is not None:
        row["champion_against_basic"] = against
    return row


@pytest.fixture
def assignments(tmp_path: Path) -> Path:
    folder = tmp_path / "selection"
    (folder / "results").mkdir(parents=True)
    against = {"relative_difference": -0.2, "holm_p_over_problems": 0.01, "decision": "better"}
    versions = {
        "1": [_detail("n2_volatility", "gru", "persistence", against)],
        "2": [
            _detail("n2_volatility", "lstm", "persistence", against),
            _detail("n1_inflation", "seasonal_naive", "seasonal_naive", None),
        ],
    }
    manifest: dict[str, Any] = {"active": "2", "history": [], "versions": {}}
    for version, rows in versions.items():
        detail = f"results/assignment_v{version}.json"
        (folder / detail).write_text(json.dumps({"problems": rows}), "utf-8")
        manifest["versions"][version] = {
            "detail": detail,
            "note": f"note {version}",
            "assignments": {r["problem"]: _entry(r["champion"], "provisional") for r in rows},
        }
    path = folder / "assignments.json"
    path.write_text(json.dumps(manifest), "utf-8")
    return path


def test_assignments_table_lists_every_version(assignments: Path) -> None:
    manifest = json.loads(assignments.read_text("utf-8"))
    text = tr.assignments_table(manifest, tr.details(manifest, assignments.parent))
    assert "| v1 champion | v1 status | v2 champion | v2 status |" in text
    assert (
        "| n2_volatility | gru | provisional | lstm | provisional | -20.0% vs persistence |" in text
    )
    # a problem new in version 2, whose champion is its basic rule
    assert "| n1_inflation | - | - | seasonal_naive |" in text
    assert "is the basic rule (seasonal_naive) | - | - |" in text
    assert text.endswith("note 2")


def test_hypotheses_table_orders_by_number_and_counts(large: dict[str, Any]) -> None:
    text = tr.hypotheses_table(large["hypotheses"])
    lines = [line for line in text.splitlines() if line.startswith("| L")]
    assert [line.split(" | ")[0] for line in lines] == ["| L1", "| L2", "| L10"]
    assert "+6.0% | +5.0% to +7.0% | 0.400 | inconclusive (neither shown) |" in lines[0]
    # a zero relative difference keeps its interval at zero rather than dividing by it
    assert "+0.0% | +0.0% to +0.0%" in lines[2]
    assert "Of the nine: 1 worse, 1 equivalent, 1 inconclusive." in text


def test_search_effect_table_counts_moves(large: dict[str, Any]) -> None:
    text = tr.search_effect_table(large["change_from_track_b"])
    assert "| n1_inflation | Deep learning | 2 | 2 | 1 | 1 | +5.0% |" in text
    assert "| n1_inflation | Classical ML | 1 | 0 | 0 | 0 | +0.0% |" in text


def test_main_writes_the_document_and_figure(
    tmp_path: Path, assignments: Path, large: dict[str, Any]
) -> None:
    results = tmp_path / "large_results.json"
    results.write_text(json.dumps(large), "utf-8")
    out = tmp_path / "RESULTS_TABLES.md"
    assert tr.main(tmp_path / "figures", out, assignments, results) == 0
    text = out.read_text("utf-8")
    assert text.startswith("# Thesis tables that need a test result (generated)")
    for heading in ("## T3.", "## T6.", "## T7."):
        assert heading in text
    assert (tmp_path / "figures" / "f12_track_l_hypotheses.png").stat().st_size > 10_000


def test_the_committed_document_matches_the_generator() -> None:
    manifest = json.loads(tr.ASSIGNMENTS.read_text("utf-8"))
    large = json.loads(tr.LARGE_RESULTS.read_text("utf-8"))
    expected = tr.results_document(manifest, tr.details(manifest, tr.ASSIGNMENTS.parent), large)
    assert tr.RESULTS_TABLES.read_text("utf-8") == expected
