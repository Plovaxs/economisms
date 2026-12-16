"""The committed validation record agrees with the files it was made from."""

import csv
import gzip
import hashlib
import importlib.util
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
ARENA = ROOT / "docs" / "arena"


def _load(name: str) -> Any:
    return json.loads((ARENA / name).read_text(encoding="utf-8"))


def _report_tool() -> ModuleType:
    path = ROOT / "tools" / "report_model_arena.py"
    spec = importlib.util.spec_from_file_location("report_model_arena", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_report_is_what_the_tool_writes_from_the_committed_files() -> None:
    tool = _report_tool()

    assert (ARENA / "VALIDATION.md").read_text(encoding="utf-8") == tool.render(tool.load_all())


def test_saved_predictions_are_the_ones_that_were_checked() -> None:
    digest = hashlib.sha256((ARENA / "validation" / "predictions.csv.gz").read_bytes())

    assert digest.hexdigest() == _load("validation/reproduce.json")["predictions_sha256"]


def test_recorded_losses_follow_from_the_saved_predictions() -> None:
    errors: defaultdict[tuple[str, str, str], list[float]] = defaultdict(list)
    with gzip.open(ARENA / "validation" / "predictions.csv.gz", "rt", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["part"] == "test":
                gap = float(row["prediction"]) - float(row["target"])
                errors[row["task"], row["model"], row["seed"]].append(gap * gap)

    record = _load("results.json")
    for name, task in record["tasks"].items():
        for key, model in task["models"].items():
            runs = [v for (t, m, _), v in errors.items() if t == name and m == key]
            assert runs, f"no saved predictions for {key} on {name}"
            assert float(np.mean(runs)) == pytest.approx(model["test_loss"], rel=1e-9)


@pytest.mark.parametrize("task", ["recession", "inflation", "volatility", "market_return"])
def test_yearly_refit_numbers_follow_from_their_saved_predictions(task: str) -> None:
    errors: defaultdict[tuple[str, str], list[float]] = defaultdict(list)
    path = ARENA / "validation" / f"refit_predictions_{task}.csv.gz"
    with gzip.open(path, "rt", newline="") as handle:
        for row in csv.DictReader(handle):
            gap = float(row["prediction"]) - float(row["target"])
            errors[row["model"], row["seed"]].append(gap * gap)

    refit = _load(f"validation/expanding_{task}.json")
    loss = {
        model: float(np.mean([v for (m, _), v in errors.items() if m == model]))
        for model in refit["skill_percent"]
    }

    for model, skill in refit["skill_percent"].items():
        assert 100 * (1 - loss[model] / loss["naive"]) == pytest.approx(skill, abs=1e-6)
    classical = ("naive", "linear", "rbf_kernel")
    assert refit["strongest_classical"] == min(classical, key=loss.__getitem__)


def test_no_recorded_check_failed() -> None:
    data = _load("validation/data.json")
    reproduce = _load("validation/reproduce.json")

    assert [c["check"] for c in data["checks"] if c["status"] not in ("pass", "note")] == []
    for task in reproduce["tasks"].values():
        assert all(task["leakage"].values())
        assert task["reference_matches_record"]
        assert max(v["largest_gap"] for v in task["cross_implementation"].values()) < 1e-4


def test_every_figure_can_be_drawn_from_the_committed_files(tmp_path: Path) -> None:
    pytest.importorskip("PySide6.QtGui")
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "arena_figures.py"), "--output", str(tmp_path)],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr[-4000:]

    drawn = sorted(p.name for p in tmp_path.glob("*.png"))

    assert drawn == sorted(p.name for p in (ARENA / "figures").glob("*.png"))
    assert len(drawn) == 17
    written = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert written == (ARENA / "figures" / "README.md").read_text(encoding="utf-8")
