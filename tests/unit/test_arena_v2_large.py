"""Track L (protocol section 9): the plan, and the property that makes a longer search an extension
of a shorter one."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("optuna")
pytest.importorskip("statsmodels")

from prometheus.arena.v2 import large, models, problems, study, verification  # noqa: E402


@pytest.fixture(scope="module")
def control() -> problems.Problem:
    return verification.control_problem("linear", series=3, months=360)


def _plan() -> dict[str, Any]:
    value: dict[str, Any] = json.loads(large.PLAN.read_text(encoding="utf-8"))
    return value


needs_plan = pytest.mark.skipif(
    not large.PLAN.is_file(), reason="the plan is part of the source checkout"
)


@needs_plan
def test_the_plan_runs_every_searched_model_of_each_panel_once_at_300_draws(
    control: problems.Problem,
) -> None:
    jobs = _plan()["jobs"]
    expected = set(models.searched_models(control))
    for panel in problems.PANELS:
        at_300 = [
            j["model"] for j in jobs if j["problem"] == panel and j["trials"] == large.TRIALS_L
        ]
        assert sorted(at_300) == sorted(expected)
        assert len(at_300) == len(set(at_300)) == 44


@needs_plan
def test_the_plan_is_ordered_by_stage_and_puts_the_cheap_models_first_and_last() -> None:
    jobs = _plan()["jobs"]
    assert [j["stage"] for j in jobs] == sorted(j["stage"] for j in jobs)
    assert {j["family"] for j in jobs if j["stage"] == 0} <= {"ml", "compressed"}
    assert {(j["family"], j["trials"]) for j in jobs if j["stage"] == 3} == {
        ("ml", large.TRIALS_CHEAP)
    }
    for stage in (1, 2):
        assert {j["family"] for j in jobs if j["stage"] == stage} <= {"deep", "hybrid", "quantum"}
        longest_first = [j["track_b_seconds"] for j in jobs if j["stage"] == stage]
        assert longest_first == sorted(longest_first, reverse=True)


@needs_plan
def test_stage_one_holds_the_deep_champion_the_hybrid_champion_and_three_more_deep_models() -> None:
    champions = json.loads(study.CHAMPIONS.read_text(encoding="utf-8"))
    jobs = _plan()["jobs"]
    for panel in problems.PANELS:
        first = {j["model"] for j in jobs if j["problem"] == panel and j["stage"] == 1}
        assert champions[panel]["D"] in first
        assert champions[panel]["H"] in first
        assert len(first) == large.DEEP_KEPT + 1
        losses = champions[panel]["validation_losses"]
        names = [j["model"] for j in jobs if j["problem"] == panel and j["family"] == "deep"]
        deep = sorted(names, key=lambda m: float(losses[m]))
        assert {m for m in first if models.family(m) == "deep"} == set(deep[: large.DEEP_KEPT])


@needs_plan
def test_every_job_has_a_track_b_selection_to_start_from() -> None:
    for job in _plan()["jobs"]:
        assert study.selection_path(job["problem"], job["model"]).is_file()


def test_a_longer_search_starts_with_the_draws_of_the_shorter_one(
    control: problems.Problem, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(problems, "build", lambda name: control)
    short = study.search("control", "ridge", trials=30, directory=tmp_path / "short")
    long = study.search("control", "ridge", trials=60, directory=tmp_path / "long")
    assert [t["params"] for t in long["trials"][:30]] == [t["params"] for t in short["trials"]]
    assert [t["validation_loss"] for t in long["trials"][:30]] == [
        t["validation_loss"] for t in short["trials"]
    ]


def test_the_track_b_journal_carries_the_search_on_and_the_prefix_is_recorded(
    control: problems.Problem, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(problems, "build", lambda name: control)
    monkeypatch.setattr(study, "SELECTION", tmp_path / "b")
    monkeypatch.setattr(study, "WORK", tmp_path / "work")
    monkeypatch.setattr(large, "CHECKPOINTS", tmp_path / "work" / "search_large")
    monkeypatch.setattr(large, "SELECTION_L", tmp_path / "l")
    track_b = study.search(
        "control",
        "ridge",
        trials=30,
        directory=tmp_path / "b",
        checkpoints=tmp_path / "work" / "search",
    )
    large._carry_over("control", "ridge")
    longer = study.search(
        "control",
        "ridge",
        trials=60,
        directory=tmp_path / "l",
        checkpoints=large.CHECKPOINTS,
    )
    assert longer["replayed_trials"] == 30
    compact = large.compact(longer, track_b)
    assert compact["prefix_matches_track_b"] is True
    assert [p["draws"] for p in compact["curve"]] == [30]
    assert len(compact["trial_validation_losses"]) == 60
    assert "trials" not in compact
    assert compact["B"]["validation_loss"] <= track_b["B"]["validation_loss"]


def test_the_curve_names_the_best_setting_among_the_first_draws() -> None:
    trials = [
        {"number": i, "params": {"i": i}, "validation_loss": 1.0 - 0.001 * i} for i in range(100)
    ]
    trials[5] = {"number": 5, "params": {"i": 5}, "error": "boom"}
    points = large.curve_points(trials)
    assert [p["draws"] for p in points] == [30, 100]
    assert points[0]["trial"] == 29 and points[1]["trial"] == 99
    assert large.curve_points(trials[:20]) == []


def test_pending_skips_what_is_written_and_keeps_the_plan_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    jobs = [
        {"stage": 0, "problem": "p", "model": "a", "trials": 300},
        {"stage": 1, "problem": "p", "model": "b", "trials": 300},
        {"stage": 3, "problem": "p", "model": "a", "trials": 3000},
    ]
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"jobs": jobs}), encoding="utf-8")
    monkeypatch.setattr(large, "PLAN", plan)
    monkeypatch.setattr(large, "SELECTION_L", tmp_path / "l")
    monkeypatch.setattr(large, "SELECTION_L3000", tmp_path / "l3000")
    (tmp_path / "l").mkdir()
    (tmp_path / "l" / "p__a.json").write_text("{}", encoding="utf-8")
    assert [(j["stage"], j["model"]) for j in large.pending()] == [(1, "b"), (3, "a")]
    assert [(j["stage"], j["model"]) for j in large.pending([3])] == [(3, "a")]
