"""Track L after its search: champions from validation, the order guard, jobs, report."""

from __future__ import annotations

import json
from concurrent.futures import Future
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from prometheus.arena.v2 import large, study
from prometheus.arena.v2 import large_eval as le
from tests.unit.test_theory_models import _problem

PANELS = ("n1_inflation", "n2_volatility", "n3_return")
MODELS = {"ridge": 0, "mlp": 1, "hybrid_lstm": 1, "random_forest": 0}


def _curve(draws: tuple[int, ...], losses: dict[int, float], params: dict[int, Any]) -> list[Any]:
    return [
        {"draws": n, "trial": i, "params": params[n], "validation_loss": losses[n]}
        for i, n in enumerate(draws)
    ]


@pytest.fixture
def setup(tmp_path: Path) -> dict[str, Any]:
    manifests = tmp_path / "docs" / "arena_v2" / "manifests"
    dirs = {0: manifests / "selection_large", 1: manifests / "selection_large"}
    dirs |= {2: dirs[0], 3: manifests / "selection_large_3000"}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    jobs = []
    track_b: dict[str, Any] = {}
    for p, panel in enumerate(PANELS):
        track_b[panel] = {"validation_losses": {"persistence": 1.0, "ar": 0.9}}
        for model, stage in MODELS.items():
            jobs.append({"stage": stage, "problem": panel, "model": model, "trials": 300})
            deep = model in ("mlp", "hybrid_lstm")
            base = 0.5 + 0.01 * p + (0.05 if model == "random_forest" else 0.0)
            losses = {30: base + 0.2, 100: base + 0.1, 300: base, 1000: base - 0.1}
            losses[3000] = base - 0.2
            params = {n: {"lookback": 12, "alpha": n} for n in large.CURVE}
            params[100] = params[30]  # the same setting again: not fitted twice
            draws = (30, 300) if deep else (30, 100, 300)
            selection = {
                "problem": panel,
                "model": model,
                "curve": _curve(draws, losses, params),
                "trial_seconds": [60.0, 120.0, 180.0],
                "prefix_matches_track_b": model == "mlp",
            }
            (dirs[stage] / f"{panel}__{model}.json").write_text(json.dumps(selection))
            if not deep:
                jobs.append({"stage": 3, "problem": panel, "model": model, "trials": 3000})
                selection["curve"] = _curve(large.CURVE, losses, params)
                selection["trial_seconds"] = [60.0] * 5
                (dirs[3] / f"{panel}__{model}.json").write_text(json.dumps(selection))
    plan = manifests / "large_plan.json"
    plan.write_text(json.dumps({"jobs": jobs}))
    reference = manifests / "champions.json"
    reference.write_text(json.dumps(track_b))
    return {"plan": plan, "dirs": dirs, "reference": reference, "out": manifests / "c.json"}


def _champions(s: dict[str, Any]) -> dict[str, Any]:
    return le.champions(
        plan_path=s["plan"], track_b=s["reference"], directories=s["dirs"], output=s["out"]
    )


def test_champions_come_from_validation_and_are_written_once(setup: dict[str, Any]) -> None:
    made = _champions(setup)
    chosen = made["panels"]["n2_volatility"]
    assert chosen["C300"] == "ridge" and chosen["D300"] == "mlp"
    assert chosen["H300"] == "hybrid_lstm" and chosen["K300"] == "hybrid_lstm:classical"
    assert chosen["C3000"] == "ridge"
    assert chosen["validation_losses_3000"]["ridge"] < chosen["validation_losses_300"]["ridge"]
    assert "ar" in chosen["validation_losses_300"]
    assert len(made["selection_sha256"]) == 3 * (4 + 2)
    assert _champions(setup)["written"] == made["written"]  # the same file again
    selection = setup["dirs"][0] / "n1_inflation__ridge.json"
    changed = json.loads(selection.read_text())
    changed["curve"][2]["validation_loss"] = 0.01
    selection.write_text(json.dumps(changed))
    with pytest.raises(le.OrderError, match="written once"):
        _champions(setup)
    selection.unlink()
    with pytest.raises(le.OrderError, match="not finished"):
        _champions(setup)


def test_the_order_guard(setup: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(le.OrderError, match="run `champions`"):
        le.check_order(setup["out"])
    _champions(setup)
    monkeypatch.setattr(le, "committed", lambda _: False)
    with pytest.raises(le.OrderError, match="not committed"):
        le.check_order(setup["out"])
    monkeypatch.setattr(le, "committed", lambda _: True)
    assert le.check_order(setup["out"])["panels"]
    (setup["dirs"][1] / "n3_return__mlp.json").write_text("{}")
    with pytest.raises(le.OrderError, match="changed after"):
        le.check_order(setup["out"])


def test_committed_reads_git(tmp_path: Path) -> None:
    assert le.committed(Path(__file__).resolve().parents[2] / "pyproject.toml")
    loose = tmp_path / "x.json"
    loose.write_text("{}")
    assert not le.committed(loose)


def test_jobs_reuse_identical_settings_and_estimate(setup: dict[str, Any]) -> None:
    planned = le.jobs(setup["plan"], setup["dirs"])
    ridge = [j for j in planned if j["problem"] == "n1_inflation" and j["model"] == "ridge"]
    assert [j["draws"] for j in ridge] == list(large.CURVE)
    assert ridge[1]["same_as"] == 30 and "same_as" not in ridge[0]
    mlp = [j for j in planned if j["problem"] == "n1_inflation" and j["model"] == "mlp"]
    assert [j["draws"] for j in mlp] == [30, 300] and mlp[0]["same_as"] == "track_b"
    hybrid = [j for j in planned if j["model"] == "hybrid_lstm" and j["draws"] == 300][0]
    assert hybrid["ablations"] == ["trainable", "classical"] and le.fits(hybrid) == 10
    assert le.fits(ridge[0]) == 1 and le.fits(ridge[1]) == 0  # ridge is deterministic
    found = le.estimate(planned, 4)
    assert found["fits"] == sum(le.fits(j) for j in planned)
    assert found["wall_hours_lower_bound"] >= found["longest_job_hours"]


def test_run_job_and_evaluate(
    setup: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    planned = le.jobs(setup["plan"], setup["dirs"])
    calls: list[tuple[str, str]] = []

    def evaluate(problem: str, name: str, *, work: Path, **_: Any) -> Path:
        if name == "random_forest":
            raise ValueError("broken")
        calls.append((problem, name))
        target = work / "evaluation" / f"{problem}__{name}.npz"
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez(target, x=np.zeros(1))
        return target

    monkeypatch.setattr(study, "evaluate", evaluate)
    work = tmp_path / "work"
    assert le.run_job(planned[0], work) == ""
    assert le.done(planned[0], work)
    assert "broken" in le.run_job(next(j for j in planned if j["model"] == "random_forest"), work)

    with pytest.raises(ValueError, match="1..12"):
        le.evaluate(planned, workers=0, work=work)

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

    monkeypatch.setattr(le, "check_order", lambda: {})
    monkeypatch.setattr(le, "ProcessPoolExecutor", Pool)
    assert le.evaluate(planned, workers=2, work=work) == 1  # random forest fails
    assert all(le.done(j, work) for j in planned if le.fits(j) and j["model"] != "random_forest")


def _predictions(planned: list[dict[str, Any]], work: Path, track_b: Path, n: int) -> None:
    rng = np.random.default_rng(0)
    problem = _problem("T02", False)
    target = problem.target

    def arrays(labels: list[str], noise: float) -> dict[str, np.ndarray]:
        out = {}
        for label in labels:
            for seed in range(5):
                for part, rows in (("test", problem.test), ("validation", problem.validation)):
                    forecast = target[rows] + rng.normal(scale=noise, size=len(rows))
                    out[f"{part}|{label}|B|{seed}"] = forecast
        return out

    for panel in PANELS:
        folder = track_b / "evaluation"
        folder.mkdir(parents=True, exist_ok=True)
        for model in ("persistence", "ar", "mlp", "hybrid_lstm"):
            labels = [model, f"{model}:classical"] if model == "hybrid_lstm" else [model]
            np.savez(folder / f"{panel}__{model}.npz", **arrays(labels, 0.5))  # type: ignore[arg-type]
        for job in (j for j in planned if j["problem"] == panel and "same_as" not in j):
            labels = [job["model"]] + (
                [f"{job['model']}:classical"] if "classical" in job["ablations"] else []
            )
            folder = le.directory(job["draws"], work) / "evaluation"
            folder.mkdir(parents=True, exist_ok=True)
            noise = 0.2 if job["model"] == "mlp" else 0.6
            np.savez(folder / f"{panel}__{job['model']}.npz", **arrays(labels, noise))  # type: ignore[arg-type]


def test_report_names_the_nine_hypotheses(
    setup: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from prometheus.arena.v2 import problems

    planned = le.jobs(setup["plan"], setup["dirs"])
    recorded = _champions(setup)
    work, track_b = tmp_path / "work", tmp_path / "track_b"
    _predictions(planned, work, track_b, 100)
    monkeypatch.setattr(problems, "build", lambda _: _problem("T02", False))
    monkeypatch.setattr("prometheus.arena.v2.statistics.RESAMPLES", 500)
    made = le.report(planned, recorded, work=work, track_b=track_b)
    assert set(made["hypotheses"]) == {f"L{i}" for i in range(1, 10)}
    first = made["hypotheses"]["L1"]
    assert first["model"] == "mlp" and first["against"] == "ridge"
    assert first["decision"] in ("better", "worse", "equivalent", "inconclusive")
    assert "p_holm" in first and first["test_months"] == len(_problem("T02", False).test)
    ridge = made["curves"]["n1_inflation"]["ridge"]
    assert [p["draws"] for p in ridge] == list(large.CURVE)
    assert "mlp" in made["change_from_track_b"]["n1_inflation"]
    with pytest.raises(le.OrderError, match="no predictions"):
        le.predictions(
            {"problem": "n1_inflation", "model": "mlp", "same_as": "track_b"}, "x", work, track_b
        )


def test_command_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    chosen = {"C300": "ar", "D300": "mlp", "H300": "h", "C3000": "ridge"}
    monkeypatch.setattr(le, "champions", lambda: {"panels": {"n1_inflation": chosen}})
    assert le.main(["champions"]) == 0
    assert "D300 mlp" in capsys.readouterr().out
    monkeypatch.setattr(le, "jobs", lambda: [])
    assert le.main(["estimate", "--workers", "2"]) == 0
    assert json.loads(capsys.readouterr().out)["jobs"] == 0
    monkeypatch.setattr(le, "evaluate", lambda planned, workers: 0)
    assert le.main(["evaluate"]) == 0
    monkeypatch.setattr(le, "check_order", lambda: {"panels": {}})
    monkeypatch.setattr(le, "report", lambda planned, recorded: {"hypotheses": {}})
    monkeypatch.setattr(le, "RESULTS_L", tmp_path / "r.json")
    assert le.main(["report"]) == 0
    assert json.loads((tmp_path / "r.json").read_text()) == {"hypotheses": {}}

    def refuse() -> Any:
        raise le.OrderError("no champions_large.json")

    monkeypatch.setattr(le, "check_order", refuse)
    with pytest.raises(SystemExit, match="no champions"):
        le.main(["report"])
