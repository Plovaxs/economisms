"""The regime split of the champions, on synthetic monthly losses."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from prometheus.selection import robustness as rb


def test_turbulence_is_distance_from_the_series_training_median_over_scale() -> None:
    target = np.array([1.0, 3.0, 10.0, 20.0, 5.0, 40.0])
    series = np.array([0, 0, 1, 1, 0, 1])
    scale = np.array([1.0, 1.0, 2.0, 2.0, 1.0, 2.0])
    train = np.array([0, 1, 2, 3])
    result = rb.turbulence(target, series, scale, train)
    # series 0: training median 2; series 1: training median 15
    assert np.allclose(result, [1.0, 1.0, 2.5, 2.5, 3.0, 12.5])


def test_masks_follow_the_written_rules() -> None:
    basic = np.array([5.0, 1.0, 1.0, 1.0, 9.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    test_turbulence = np.array([0.0, 0.0, 9.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0])
    train_turbulence = np.arange(11, dtype=float)  # 80th percentile: 8
    found = rb.masks(test_turbulence, train_turbulence, basic)
    assert found["S1_time"].tolist() == [True] * 5 + [False] * 5
    assert np.flatnonzero(found["S2_turbulence"]).tolist() == [2]
    # 20% of ten months, the two highest basic-rule losses
    assert np.flatnonzero(found["S3_hard_for_basic_rule"]).tolist() == [0, 4]


def test_describe_reports_small_groups_without_an_interval() -> None:
    model = np.full(30, 0.9)
    basic = np.ones(30)
    small = np.zeros(30, dtype=bool)
    small[:5] = True
    assert rb.describe(model, basic, small, resamples=50) == {"months": 5, "note": "too few months"}
    whole = rb.describe(model, basic, ~small, resamples=50)
    assert whole["months"] == 25
    assert abs(whole["relative_difference"] + 0.1) < 1e-12
    assert whole["interval90_low"] <= -0.1 <= whole["interval90_high"]


def _monthly(name: str) -> np.ndarray:
    rng = np.random.default_rng(7)
    base = 1.0 + rng.random(40)
    return base if name == "basic" else base * (0.8 if name == "good" else 1.1)


def test_split_problem_and_render() -> None:
    models = rb.models_of(
        "p",
        {"champion": "good"},
        {"p": {"C300": "good", "D300": "bad", "H300": "bad"}},
    )
    assert models == {"good": ["champion", "C300"], "bad": ["D300", "H300"]}
    result = rb.split_problem(
        _monthly, models, "basic", np.linspace(0, 1, 40), np.linspace(0, 1, 100), resamples=50
    )
    assert result["test_months"] == 40
    assert result["group_months"] == {
        "S1_time": 20,
        "S2_turbulence": 8,
        "S3_hard_for_basic_rule": 8,
    }
    good = result["models"]["good"]
    assert abs(good["whole_test"]["relative_difference"] + 0.2) < 1e-12
    assert good["S2_turbulence"]["first"]["note"] == "too few months"
    assert abs(good["S1_time"]["second"]["relative_difference"] + 0.2) < 1e-12
    text = rb.render({"problems": {"p": result}})
    assert "## p (basic rule `basic`, 40 test months)" in text
    assert "| `good` (champion, C300) | -20.0% [" in text
    assert "too few months (8)" in text
    assert "S2 calm (32)" in text


def test_main_writes_both_files(tmp_path: Path) -> None:
    result = {
        "problems": {
            "p": rb.split_problem(
                _monthly,
                {"good": ["champion"]},
                "basic",
                np.zeros(40),
                np.zeros(10),
                resamples=50,
            )
        }
    }
    assert rb.main(tmp_path, result) == 0
    written = json.loads((tmp_path / "results" / "regime_split.json").read_text("utf-8"))
    assert written["problems"]["p"]["group_months"]["S2_turbulence"] == 0
    assert (tmp_path / "REGIME_SPLIT.md").read_text("utf-8").startswith("# Regime split")


def test_the_recorded_document_matches_the_recorded_result() -> None:
    recorded = json.loads((rb.OUTPUT / "results" / "regime_split.json").read_text("utf-8"))
    assert recorded["exploratory"] is True
    assert set(recorded["problems"]) == set(rb.PROBLEMS)
    assert (rb.OUTPUT / "REGIME_SPLIT.md").read_text("utf-8") == rb.render(recorded)
