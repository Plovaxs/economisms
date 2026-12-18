"""The recorded result of the second model arena, as the web card and `econosim arena2` show it.

These tests need neither torch nor the search libraries: the summary is read from files.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from prometheus.arena.v2 import summary

pytestmark = pytest.mark.skipif(
    not (summary.OUTPUT / "manifests" / "champions.json").is_file(),
    reason="the second arena's recorded results are in the source checkout only",
)


def test_the_web_summary_is_what_the_recorded_results_say() -> None:
    recorded = json.loads(summary.SUMMARY.read_text(encoding="utf-8"))
    assert recorded == json.loads(json.dumps(summary.build()))


def test_the_six_pre_specified_comparisons_are_all_there() -> None:
    recorded = json.loads(summary.SUMMARY.read_text(encoding="utf-8"))
    hypotheses = recorded["hypotheses"]
    assert [h["id"] for h in hypotheses] == ["H1", "H2", "H3", "H4", "H5", "H6"]
    assert {h["decision"] for h in hypotheses} <= {"better", "worse", "equivalent", "inconclusive"}
    for h in hypotheses:
        assert 0.0 <= h["pHolm"] <= 1.0
        assert h["model"] != h["against"]


def test_every_panel_names_its_champions_from_validation_and_ranks_by_test_loss() -> None:
    recorded = json.loads(summary.SUMMARY.read_text(encoding="utf-8"))
    for problem in recorded["problems"]:
        models = problem["models"]
        assert [m["testLoss"] for m in models] == sorted(m["testLoss"] for m in models)
        named = {m["role"] for m in models if m["role"]}
        assert named <= {"C", "D", "H"}


def test_the_command_prints_the_comparisons_and_the_research_only_notice(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert summary.main(["--top", "3"]) == 0
    printed = capsys.readouterr().out
    assert "Research evidence only" in printed
    for number in range(1, 7):
        assert f"H{number}" in printed


def test_the_summary_module_does_not_pull_in_the_numerical_libraries() -> None:
    code = (
        "import sys; import prometheus.arena.v2.summary; "
        "heavy = {'numpy', 'torch', 'sklearn', 'optuna', 'pandas', 'statsmodels'}; "
        "sys.exit(1 if heavy & set(sys.modules) else 0)"
    )
    assert subprocess.run([sys.executable, "-I", "-c", code], check=False).returncode == 0


def test_the_command_rebuilds_the_summary_from_the_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    target = tmp_path / "data" / "arena-v2.json"
    monkeypatch.setattr(summary, "SUMMARY", target)
    monkeypatch.setitem(summary.TITLES, "e_nothing", "a problem with no result")
    assert summary.main(["--write"]) == 0
    assert "written" in capsys.readouterr().out
    assert json.loads(target.read_text(encoding="utf-8")) == json.loads(json.dumps(summary.build()))
    assert summary.main(["--top", "2"]) == 0
    assert "Recorded results" in capsys.readouterr().out


def test_the_command_says_so_when_the_recorded_summary_is_not_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(summary, "SUMMARY", tmp_path / "missing.json")
    assert summary.main([]) == 2
    assert "source checkout" in capsys.readouterr().err
