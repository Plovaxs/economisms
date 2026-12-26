"""What the desktop window shows of the model selection: router answers and the search monitor."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from prometheus.desktop import selection
from prometheus.selection import router


def _manifest(tmp_path: Path, status: str = "provisional") -> Path:
    entry = {
        "basic_rule": "seasonal_naive",
        "challengers": ["svr"],
        "champion": "sarima",
        "champion_family": "econometric",
        "status": status,
    }
    manifest: dict[str, Any] = {
        "active": "3",
        "history": [],
        "versions": {"3": {"detail": "d.json", "assignments": {"n1_inflation": entry}}},
    }
    path = tmp_path / "assignments.json"
    path.write_text(json.dumps(manifest), "utf-8")
    return path


def test_advice_names_a_usable_champion(tmp_path: Path) -> None:
    text = selection.advice("inflationcast", _manifest(tmp_path))
    assert text is not None
    assert text.startswith("Model selection (assignments version 3): sarima (econometric, ")
    assert "provisional) on n1_inflation" in text and "not approved" in text


def test_advice_points_to_the_basic_rule(tmp_path: Path) -> None:
    text = selection.advice("inflationcast", _manifest(tmp_path, "basic_rule_only"))
    assert text is not None and "beat the basic rule seasonal_naive on n1_inflation" in text


def test_advice_for_tasks_without_evidence_or_labs_without_tasks(tmp_path: Path) -> None:
    path = _manifest(tmp_path)
    recession = selection.advice("recessionnet_kaggle", path)
    assert (
        recession is not None and "insufficient evidence on e_recession (not assigned)" in recession
    )
    assert selection.advice("neural_sde", path) is None
    missing = selection.advice("qmacro", tmp_path / "absent.json")
    assert missing == "Model selection: no assignment manifest in this installation."


def test_describe_without_a_problem_or_version() -> None:
    answer = router.Route("ppi", "insufficient_evidence", reason="not_studied: no data")
    assert selection.describe(answer) == (
        "Model selection: insufficient evidence (not_studied: no data)."
    )


def test_routes_markdown_answers_every_task(tmp_path: Path) -> None:
    text = selection.routes_markdown(_manifest(tmp_path))
    assert "from version 3 of the assignments" in text
    assert (
        "| Inflation prediction (CPI) | `provisional` | n1_inflation | `sarima` | champion |"
        in text
    )
    assert "| PPI forecasting | `insufficient_evidence` | - | `-` |" in text
    assert "No assignment manifest" in selection.routes_markdown(tmp_path / "absent.json")


def test_routes_markdown_on_the_recorded_manifest() -> None:
    text = selection.routes_markdown()
    assert text.count("| Financial volatility estimation |") == 2


def _job(model: str, trials: int = 10) -> dict[str, Any]:
    return {
        "stage": 0,
        "problem": "n1_inflation",
        "model": model,
        "trials": trials,
        "track_b_seconds": 3.0,
    }


def test_monitor_markdown_lists_running_jobs(tmp_path: Path) -> None:
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"jobs": [_job("lstm"), _job("gru")]}), "utf-8")
    journals = tmp_path / "journals"
    journals.mkdir()
    lines = ['{"stamp": 1}'] + [json.dumps({"trial": i}) for i in range(4)]
    (journals / "n1_inflation__lstm.jsonl").write_text("\n".join(lines), "utf-8")
    text = selection.monitor_markdown(plan, {0: tmp_path / "sel"}, journals, workers=2)
    assert "| 2 | 0 | 1 | 0 | 1 |" in text
    assert "| 4 |" in text
    assert "| n1_inflation lstm | running |" in text
    assert "This machine now: " in text
    assert "No search plan" in selection.monitor_markdown(tmp_path / "absent.json")


def test_monitor_markdown_without_readings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"jobs": []}), "utf-8")
    monkeypatch.setattr(selection.monitor, "resources", lambda path: {})
    text = selection.monitor_markdown(plan, {}, tmp_path)
    assert "This machine now: no readings offered." in text


def test_paths_match_the_search_module() -> None:
    from prometheus.arena.v2 import large

    assert selection.PLAN == large.PLAN
    assert selection.JOURNALS == large.CHECKPOINTS
    assert selection.SELECTION_DIRS == {s: large.directory_of(s) for s in (0, 1, 2, 3)}


def test_the_window_side_does_not_import_torch() -> None:
    code = (
        "import sys; from prometheus.desktop import selection, arena2; "
        "selection.advice('inflationcast'); print('torch' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
