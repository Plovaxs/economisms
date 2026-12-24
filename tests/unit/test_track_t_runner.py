"""The track T runner: the plan, each job kind on synthetic panels, and the guards."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import Future
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from prometheus.arena.v2 import sources
from prometheus.arena.v2.problems import Problem, development
from prometheus.selection import trackt
from prometheus.selection.panels import core, risk, text
from tests.unit import track_t_synthetic as synthetic
from tests.unit.test_count_models import problem as count_problem  # noqa: F401  (fixture)
from tests.unit.test_theory_models import _problem

FAST = {"trials": 2, "max_epochs": 2}


@pytest.fixture(scope="module")
def quantile_problem(tmp_path_factory: pytest.TempPathFactory) -> Problem:
    folder = tmp_path_factory.mktemp("arena")
    payload, manifest = synthetic.french_daily(days=900)
    (folder / sources.DAILY_FILE).write_bytes(payload)
    (folder / sources.MANIFEST).write_bytes(manifest)
    return risk.build_t16(folder)[0]


@pytest.fixture(scope="module")
def text_panel(tmp_path_factory: pytest.TempPathFactory) -> text.TextPanel:
    folder = tmp_path_factory.mktemp("text")
    listing = {}
    for name, payload in {
        text.SENTIMENT_FILE: synthetic.sentiment_zip(120),
        text.LEXICON_FILE: synthetic.lm_dictionary(),
    }.items():
        (folder / name).write_bytes(payload)
        listing[name] = {"sha256": hashlib.sha256(payload).hexdigest()}
    manifest = folder / "manifest.json"
    manifest.write_text(json.dumps({"files": listing}))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(core, "DATA_MANIFEST", manifest)
        return text.build_t15(folder)


def _manifests(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    window = {"samples": {"train": 100, "validation": 50, "test": 50}, "window_periods": 12}
    entries = {
        "T02": {**window, "channels": [{}] * 8, "target_channel": 0},
        "T09": {**window, "channels": [{}] * 4, "kind": "classification"},
        "T13": {**window, "channels": [{}] * 2, "target_channel": 0},
        "T15": {"samples": {"train": 10, "validation": 5, "test": 5}, "kind": "text"},
        "T16": {**window, "channels": [{}] * 7, "target_channel": 0},
        "T17": {"samples": {"train": 9, "validation": 9, "test": 9}},
    }
    for panel, entry in entries.items():
        (folder / f"{panel}.json").write_text(json.dumps({"panel": panel, **entry}))
    return folder


def test_the_plan_covers_each_kind_lightest_first(tmp_path: Path) -> None:
    made = trackt.plan(_manifests(tmp_path))
    jobs = made["jobs"]
    by_panel: dict[str, set[str]] = {}
    for job in jobs:
        by_panel.setdefault(job["panel"], set()).add(job["kind"])
    assert "T17" not in by_panel and "T17" in made["left_out"]
    assert by_panel["T15"] == {"text"}
    assert by_panel["T16"] == {"quantile", "deep_quantile"}
    assert by_panel["T13"] == {"reference", "count", "deep_count"}
    assert "econometric" in by_panel["T09"] and "econometric" not in by_panel["T02"]
    assert {"ml", "deep", "hybrid", "quantum", "compressed"} <= by_panel["T02"]
    weights = [j["weight"] for j in jobs]
    assert weights == sorted(weights)
    assert len({j["key"] for j in jobs}) == len(jobs)
    assert not any(j["model"] == "deepar" for j in jobs if j["panel"] in ("T13", "T16"))
    # a classification panel has no target history, so networks that need it are left out
    t09 = {j["model"] for j in jobs if j["panel"] == "T09"}
    t02 = {j["model"] for j in jobs if j["panel"] == "T02"}
    assert t09 < t02 | {"logit", "probit", "basic_and_theory"}
    assert trackt.key({"panel": "T16", "kind": "deep_quantile", "model": "mlp", "level": 0.01}) == (
        "T16__deep_quantile__mlp_q01"
    )


def test_window_panel_jobs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    crisis = _problem("T09", True)
    crisis = replace(crisis, basic={"base_rate": np.full(len(crisis.target), 0.3)})
    loaded = {"T09": development(crisis), "T02": development(_problem("T02", False))}
    monkeypatch.setattr(trackt, "load", loaded.__getitem__)

    reference = trackt.execute({"panel": "T09", "kind": "reference", "model": "basic_and_theory"})
    assert "basic:base_rate" in reference["losses"]
    assert any(k.startswith("theory:") for k in reference["losses"])
    assert reference["validation_loss"] == min(reference["losses"].values())

    logit = trackt.execute({"panel": "T09", "kind": "econometric", "model": "logit"})
    assert 0 < logit["validation_loss"] < 1

    job = {"panel": "T02", "kind": "ml", "model": "ridge", **FAST}
    first = trackt.execute(job, journals=tmp_path)
    assert len(first["trials"]) == 2 and np.isfinite(first["validation_loss"])
    again = trackt.execute(job, journals=tmp_path)  # replayed from the journal
    assert again["validation_loss"] == first["validation_loss"]

    deep = trackt.execute(
        {"panel": "T02", "kind": "deep", "model": "mlp", **FAST}, journals=tmp_path
    )
    assert all("epochs" in t for t in deep["trials"] if "validation_loss" in t)

    def broken(*_: Any, **__: Any) -> Any:
        raise ValueError("no fit")

    monkeypatch.setattr("prometheus.arena.v2.models.fit", broken)
    with pytest.raises(ValueError, match="every trial failed"):
        trackt.execute({"panel": "T02", "kind": "ml", "model": "lasso", **FAST}, journals=tmp_path)


def test_count_quantile_and_text_jobs(
    monkeypatch: pytest.MonkeyPatch,
    count_problem: Problem,  # noqa: F811
    quantile_problem: Problem,
    text_panel: text.TextPanel,
) -> None:
    loaded = {
        "T13": development(count_problem),
        "T16": development(quantile_problem),
        "T15": text_panel,
    }
    monkeypatch.setattr(trackt, "load", loaded.__getitem__)
    reference = trackt.execute({"panel": "T13", "kind": "reference", "model": "basic_and_theory"})
    assert reference["losses"] and not reference["theory"]
    poisson = trackt.execute({"panel": "T13", "kind": "count", "model": "poisson"})
    boosted = trackt.execute({"panel": "T13", "kind": "count", "model": "lightgbm_poisson", **FAST})
    assert poisson["validation_loss"] > 0 and len(boosted["trials"]) == 2
    deep = trackt.execute({"panel": "T13", "kind": "deep_count", "model": "mlp", **FAST})
    assert np.isfinite(deep["validation_loss"])
    quantile = trackt.execute({"panel": "T16", "kind": "quantile", "model": "quantile_regression"})
    assert quantile["validation_loss"] > 0
    pinball = trackt.execute(
        {"panel": "T16", "kind": "deep_quantile", "model": "mlp", "level": 0.05, **FAST}
    )
    assert np.isfinite(pinball["validation_loss"])
    words = trackt.execute({"panel": "T15", "kind": "text", "model": "tfidf_logistic", **FAST})
    assert words["name"] == "tfidf_logistic" and len(words["trials"]) == 2


def test_load_checks_the_fingerprint(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    count_problem: Problem,  # noqa: F811
    quantile_problem: Problem,
    text_panel: text.TextPanel,
) -> None:
    from prometheus.selection import panels

    split = core.Split(1, ("a", "b"), ("c", "d"), ("e", "f"), 10)
    recorded = {
        "T13": core.fingerprint(count_problem),
        "T15": text.fingerprint(text_panel),
        "T16": str(risk.manifest(quantile_problem, split)["fingerprint_sha256"]),
    }
    for panel, digest in recorded.items():
        (tmp_path / f"{panel}.json").write_text(json.dumps({"fingerprint_sha256": digest}))
    monkeypatch.setattr(core, "PANEL_MANIFESTS", tmp_path)
    monkeypatch.setattr(panels, "build", lambda _: (SimpleNamespace(problem=count_problem), None))
    monkeypatch.setattr(text, "build_t15", lambda: text_panel)
    monkeypatch.setattr(risk, "build_t16", lambda: (quantile_problem, split, []))
    trackt.load.cache_clear()
    try:
        assert len(trackt.load("T13").test) == 0  # the test part is removed
        assert trackt.load("T15") is text_panel
        assert len(trackt.load("T16").test) == 0
        (tmp_path / "T13.json").write_text(json.dumps({"fingerprint_sha256": "0" * 64}))
        trackt.load.cache_clear()
        with pytest.raises(core.DataError, match="differs"):
            trackt.load("T13")
    finally:
        trackt.load.cache_clear()


def test_run_job_status_and_refusals(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    results, journals = tmp_path / "selection", tmp_path / "journals"
    good = {"panel": "T02", "kind": "ml", "model": "ridge", "key": "T02__ml__ridge"}
    bad = {"panel": "T02", "kind": "ml", "model": "lasso", "key": "T02__ml__lasso"}
    waiting = {"panel": "T03", "kind": "ml", "model": "ridge", "key": "T03__ml__ridge"}
    made = {"jobs": [good, bad, waiting]}

    def execute(job: Any, *, journals: Path) -> dict[str, Any]:
        if job["model"] == "lasso":
            raise ValueError("broken")
        return {"validation_loss": np.float64(0.5), "best": np.arange(2)}

    monkeypatch.setattr(trackt, "execute", execute)
    assert trackt.run_job(good, results, journals) == ""
    assert "broken" in trackt.run_job(bad, results, journals)
    written = json.loads((results / "T02__ml__ridge.json").read_text())
    assert written["validation_loss"] == 0.5 and written["best"] == [0, 1]

    (results / "T03__ml__ridge.started").write_text("0 1\n")
    now = (results / "T03__ml__ridge.started").stat().st_mtime
    report = trackt.status(made, results, journals, now=now)
    assert (report["finished"], report["failed"], report["running"]) == (1, 1, 1)
    later = trackt.status(made, results, journals, now=now + 7 * 3600)
    assert later["stale"] == 1 and later["panels"]["T03"]["stale"] == 1
    (results / "T03__ml__ridge.started").unlink()
    assert trackt.status(made, results, journals)["pending"] == 1

    with pytest.raises(ValueError, match="1..12"):
        trackt.run(made, workers=13, results=results, journals=journals)
    monkeypatch.setattr(trackt, "track_l_unfinished", lambda: 3)
    with pytest.raises(trackt.TrackLRunning):
        trackt.run(made, workers=2, results=results, journals=journals)

    class Pool:
        def __init__(self, *_: Any, **__: Any) -> None:
            pass

        def __enter__(self) -> Pool:
            return self

        def __exit__(self, *_: Any) -> None:
            pass

        def submit(self, function: Any, *args: Any) -> Future[str]:
            future: Future[str] = Future()
            future.set_result(function(*args))
            return future

    monkeypatch.setattr(trackt, "track_l_unfinished", lambda: 0)
    monkeypatch.setattr(trackt, "ProcessPoolExecutor", Pool)
    assert trackt.pending(made, ["T03"], results) == [waiting]
    assert trackt.run(made, workers=1, results=results, journals=journals) == 1  # lasso fails
    assert trackt.run(made, workers=1, panels=["T03"], results=results, journals=journals) == 0


def test_track_l_check_and_the_command_line(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from prometheus.arena.v2 import large

    monkeypatch.setattr(large, "PLAN", tmp_path / "none.json")
    assert trackt.track_l_unfinished() == 0
    plan = tmp_path / "large_plan.json"
    plan.write_text(json.dumps({"jobs": [{"stage": 1, "problem": "p", "model": "a"}] * 2}))
    monkeypatch.setattr(large, "PLAN", plan)
    monkeypatch.setattr(large, "directory_of", lambda _: tmp_path)
    assert trackt.track_l_unfinished() == 2
    (tmp_path / "p__a.json").write_text("{}")
    assert trackt.track_l_unfinished() == 0

    monkeypatch.setattr(core, "PANEL_MANIFESTS", _manifests(tmp_path / "manifests"))
    monkeypatch.setattr(trackt, "PLAN", tmp_path / "work" / "plan.json")
    monkeypatch.setattr(trackt, "RESULTS", tmp_path / "work" / "selection")
    monkeypatch.setattr(trackt, "JOURNALS", tmp_path / "work" / "journals")
    with pytest.raises(SystemExit, match="no plan"):
        trackt.main(["status"])
    assert trackt.main(["plan"]) == 0
    assert "jobs: T15 8" in capsys.readouterr().out
    assert trackt.main(["status"]) == 0
    assert json.loads(capsys.readouterr().out)["pending"] > 0
    with pytest.raises(SystemExit, match="1..12"):
        trackt.main(["run", "--workers", "20"])
