"""Assignments version 2 (Track L) on synthetic losses: same rules, v1 entries carried for E."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from prometheus.arena.v2 import large, large_eval, problems, study
from prometheus.selection import assign, assign_v2
from tests.unit import regime_synthetic


def _v1_entry(problem: str, champion: str, track: str) -> dict[str, Any]:
    return {
        "problem": problem,
        "track": track,
        "basic_rule": "expanding_mean",
        "champion": champion,
        "champion_family": assign.family_of(champion),
        "status": "insufficient_evidence",
        "champion_against_basic": {},
        "against_basic_rule": {
            champion: {
                "p_value": 0.01,
                "difference": -0.1,
                "relative_difference": -0.1,
                "interval90_low": -0.2,
                "interval90_high": -0.05,
                "interval95_low": -0.25,
                "interval95_high": -0.02,
                "margin": 0.02,
                "diebold_mariano_p": 0.02,
            }
        },
        "challengers": [],
        "rejected": [],
    }


def _files(tmp_path: Path) -> tuple[Path, Path]:
    champions = tmp_path / "champions_large.json"
    champions.write_text(
        json.dumps(
            {
                "panels": {
                    "n1_inflation": {
                        "validation_losses_300": {
                            "expanding_mean": 1.0,
                            "ridge": 0.8,
                            "lstm": 0.7,
                            "arima": 0.9,
                        }
                    }
                }
            }
        )
    )
    v1 = tmp_path / "assignment_v1.json"
    v1.write_text(
        json.dumps(
            {
                "problems": [
                    _v1_entry("n1_inflation", "ridge", "N"),
                    _v1_entry("e_recession", "logit", "E"),
                ]
            }
        )
    )
    return champions, v1


def _fake_loader(problem: str, planned: Any, **_: Any) -> tuple[Any, Any]:
    rng = np.random.default_rng(0)
    base = rng.gamma(2.0, 0.5, size=120)
    scale = {"expanding_mean": 1.0, "ridge": 0.9, "lstm": 0.6, "arima": 1.02}

    def monthly(model: str) -> np.ndarray:
        result: np.ndarray = base * scale[model]
        return result

    def measured(model: str) -> dict[str, Any]:
        return {"test_loss": float(monthly(model).mean()), "seed_loss_sd": 0.0}

    return monthly, measured


def test_version_two_uses_track_l_and_carries_the_exploratory_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    champions, v1 = _files(tmp_path)
    costs = tmp_path / "costs.json"
    costs.write_text(json.dumps({"n1_inflation": {}}))
    monkeypatch.setattr(assign_v2, "monthly_loader", _fake_loader)
    found = assign_v2.compute(
        champions_path=champions,
        v1_detail=v1,
        planned=[],
        costs_path=costs,
        resamples=500,
        check=False,
    )
    by = {p["problem"]: p for p in found}
    n1 = by["n1_inflation"]
    assert n1["champion"] == "lstm" and n1["version_1_champion"] == "ridge"
    assert n1["draws"] == large.TRIALS_L
    assert n1["against_basic_rule"]["lstm"]["decision"] == "better"
    assert n1["status"]
    e = by["e_recession"]
    assert e["carried_from_version"] == "1" and e["champion"] == "logit"
    assert "status" in e and "champion_against_basic" in e  # finish() recomputed over all
    rows = {r["problem"]: r for r in assign_v2.changes(found, v1)}
    assert rows["n1_inflation"]["changed"] and rows["e_recession"]["champion_v2"] == "logit"
    assert rows["e_recession"]["carried"]


def test_compute_checks_the_order_first(tmp_path: Path) -> None:
    champions, v1 = _files(tmp_path)
    with pytest.raises(large_eval.OrderError):
        assign_v2.compute(champions_path=champions, v1_detail=v1, planned=[])


def test_selection_dirs() -> None:
    assert assign_v2.selection_dirs("n1_inflation", "arima") == study.SELECTION
    assert assign_v2.selection_dirs("n1_inflation", "catboost").name == "selection_large_3000"
    assert assign_v2.selection_dirs("n1_inflation", "tcn").name == "selection_large"


def test_monthly_loader_reads_300_draw_and_track_b_predictions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built = regime_synthetic.panel(gap=False)
    monkeypatch.setattr(problems, "build", lambda name: built)
    asked: list[Any] = []

    def predictions(job: Any, label: str, work: Any, track_b: Any) -> dict[str, np.ndarray]:
        asked.append(dict(job))
        seeds = 3 if job.get("same_as") is None else 1
        return {"test": np.zeros((seeds, len(built.test)))}

    monkeypatch.setattr(large_eval, "predictions", predictions)
    planned = [
        {"problem": "p", "model": "lstm", "draws": large.TRIALS_L},
        {"problem": "p", "model": "lstm", "draws": 30},
    ]
    monthly, measured = assign_v2.monthly_loader("p", planned)
    assert monthly("lstm").shape[0] > 0
    assert measured("lstm")["seed_loss_sd"] == pytest.approx(0.0)
    assert measured("expanding_mean")["test_loss"] >= 0.0
    assert asked[0]["draws"] == large.TRIALS_L and asked[1]["same_as"] == "track_b"
    assert len(asked) == 2  # cached
    with pytest.raises(large_eval.OrderError, match="no 300-draw job"):
        monthly("tcn")
