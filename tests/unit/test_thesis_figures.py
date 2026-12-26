"""The thesis figures and tables that need no test result, on synthetic manifests and selections."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from prometheus.selection import thesisfigures as tf
from prometheus.selection import trackt


def _manifest(panel: str, **extra: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "panel": panel,
        "title": f"{panel} target",
        "frequency": "M",
        "series": ["a", "b"],
        "channels": [{"name": "x"}],
        "samples": {"train": 60, "validation": 20, "test": 20},
        "sources": {"file|one.csv": "0" * 64},
        "timing": ["first rule.", "second rule"],
        "window_periods": 12,
        "target_channel": 0,
        "split": {
            "train": ["1990-01", "1999-12"],
            "validation": ["2000-02", "2003-12"],
            "test": ["2004-02", "2007-12-15"],
        },
    }
    base.update(extra)
    return base


def _selection(problem: str, model: str, family: str, draws: list[int]) -> dict[str, Any]:
    curve = [{"draws": d, "validation_loss": 1.0 / (1 + i)} for i, d in enumerate(draws)]
    return {
        "problem": problem,
        "model": model,
        "family": family,
        "curve": curve,
        "trial_seconds": [3600.0] * draws[-1],
    }


def _write(folder: Path, items: dict[str, dict[str, Any]]) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name, item in items.items():
        (folder / f"{name}.json").write_text(json.dumps(item), "utf-8")
    return folder


@pytest.fixture
def entries() -> list[dict[str, Any]]:
    return [
        _manifest("T01"),
        _manifest("T11", split={"rule": "stratified"}, timing=[]),
        _manifest("T17", title=None, sources={}, series=[], channels=[], frequency=None),
    ]


def test_year_reads_years_months_and_days() -> None:
    assert tf.year("1990") == 1990.0
    assert tf.year("1990-07") == pytest.approx(1990.5)
    assert tf.year("1990-01-01") == 1990.0


def test_selections_prefer_the_3000_draw_file(tmp_path: Path) -> None:
    short = _selection("n1_inflation", "xgboost", "ml", [30, 100, 300])
    long = _selection("n1_inflation", "xgboost", "ml", [30, 100, 300, 1000, 3000])
    a = _write(tmp_path / "300", {"n1_inflation__xgboost": short})
    b = _write(tmp_path / "3000", {"n1_inflation__xgboost": long})
    chosen = tf.selections(a, b)
    assert len(chosen["n1_inflation__xgboost"]["curve"]) == 5


def test_figures_are_written(tmp_path: Path, entries: list[dict[str, Any]]) -> None:
    chosen = {
        "n1_inflation__tcn": _selection("n1_inflation", "tcn", "deep", [30, 100, 300]),
        "n1_inflation__xgboost": _selection("n1_inflation", "xgboost", "ml", [30, 100, 3000]),
        "n2_volatility__vqc": _selection("n2_volatility", "vqc", "quantum", [30, 300]),
    }
    paths = [
        tf.evidence_layers(tmp_path),
        tf.splits(entries, tmp_path),
        tf.search_curves(chosen, tmp_path),
    ]
    assert all(p.is_file() and p.stat().st_size > 1000 for p in paths)


def test_tables(entries: list[dict[str, Any]]) -> None:
    made = {
        "jobs": [
            {"panel": "T01", "kind": "reference"},
            {"panel": "T01", "kind": "deep"},
            {"panel": "T15", "kind": "text"},
        ],
        "left_out": {"T17": "a decision layer"},
    }
    chosen = {"a": _selection("n1_inflation", "tcn", "deep", [30, 100])}
    text = tf.tables_document(entries, made, chosen)
    assert "| T01 | T01 target | M | 2 | 1 | 60 | 20 | 20 | file\\|one.csv |" in text
    assert "| T17 | Allocation: a decision layer" in text
    assert "| T01 | first rule; second rule |" in text
    assert "T11 |" not in text.split("## F2")[1].split("## T2")[0]  # no timing, no row
    assert "| all | 1 | 1 | 1 | 3 |" in text
    assert "Left out of the plan: T17: a decision layer." in text
    assert "| Deep learning | 100 | 100 |" in text


def test_main_writes_everything(
    tmp_path: Path, entries: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    manifests = _write(tmp_path / "panels", {e["panel"]: e for e in entries[:1]})
    chosen = {"a": _selection("n1_inflation", "tcn", "deep", [30, 100, 300])}
    monkeypatch.setattr(tf, "selections", lambda: chosen)
    monkeypatch.setattr(trackt, "plan", lambda folder: {"jobs": [], "left_out": {}})
    tables = tmp_path / "TABLES.md"
    assert tf.main(tmp_path / "figures", tables, manifests) == 0
    assert tables.read_text("utf-8").startswith("# Thesis tables")
    assert len(list((tmp_path / "figures").glob("*.png"))) == 3


def test_manifests_default_folder_is_the_committed_one() -> None:
    assert {e["panel"] for e in tf.manifests()} >= {"T01", "T19"}
