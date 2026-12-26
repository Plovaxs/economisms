"""Task-specific model selection: registry, assignments, router, monitor and the recorded manifest.

Everything that writes does so into pytest's temporary directories; the recorded manifest and the
arena's files are only read.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest

from prometheus.selection import __main__ as entry
from prometheus.selection import assign, documents, monitor, registry, router, tasks

ROOT = Path(__file__).resolve().parents[2]
RECORDED = ROOT / "docs" / "model_selection"
CHAMPIONS = ROOT / "docs" / "arena_v2" / "manifests" / "champions.json"


# ---------------------------------------------------------------- registry


def _journal(path: Path, problem: str, model: str, losses: list[float], cut: bool = False) -> None:
    stamp = {"problem": problem, "model": model, "seed": 100}
    lines = [json.dumps(stamp)]
    lines += [
        json.dumps({"number": i, "params": {"a": i}, "seconds": 1.0, "validation_loss": v})
        for i, v in enumerate(losses)
    ]
    text = "\n".join(lines) + "\n"
    if cut:
        text += '{"number": 99, "params": {'  # what a stop in the middle of a write leaves
    path.write_text(text, encoding="utf-8")


def _evaluation(path: Path, problem: str, model: str) -> None:
    runs = {
        f"{model}|{track}|{seed}": {"validation_loss": 0.5, "fit_seconds": 2.0, "parameters": 10}
        for track in ("A", "B")
        for seed in range(2)
    }
    path.write_text(
        json.dumps({"problem": problem, "model": model, "runs": runs}), encoding="utf-8"
    )


def test_importing_twice_changes_nothing_and_a_changed_file_replaces_its_rows(
    tmp_path: Path,
) -> None:
    journals, evaluations = tmp_path / "j", tmp_path / "e"
    journals.mkdir()
    evaluations.mkdir()
    _journal(journals / "p__m.jsonl", "p", "m", [0.3, 0.2])
    _evaluation(evaluations / "p__m.json", "p", "m")
    db = registry.connect(tmp_path / "r.sqlite3")
    first = registry.build(db, [("L", journals)], evaluations)
    assert first == {
        "journals": 1,
        "journals_unchanged": 0,
        "evaluations": 1,
        "evaluations_unchanged": 0,
    }
    again = registry.build(db, [("L", journals)], evaluations)
    assert again["journals"] == 0 and again["journals_unchanged"] == 1
    assert again["evaluations_unchanged"] == 1
    assert db.execute("SELECT COUNT(*) FROM trials").fetchone()[0] == 2
    assert db.execute("SELECT COUNT(*) FROM evaluation_runs").fetchone()[0] == 4
    _journal(journals / "p__m.jsonl", "p", "m", [0.3, 0.2, 0.1])
    registry.build(db, [("L", journals)])
    assert db.execute("SELECT COUNT(*) FROM trials").fetchone()[0] == 3
    assert registry.summary(db)["tracks"]["L"] == {"searches": 1, "trials": 3}


def test_a_line_cut_short_by_a_stop_is_left_out(tmp_path: Path) -> None:
    path = tmp_path / "p__m.jsonl"
    _journal(path, "p", "m", [0.4, 0.3], cut=True)
    db = registry.connect(tmp_path / "r.sqlite3")
    assert registry.import_journal(db, path, "B")
    assert db.execute("SELECT COUNT(*) FROM trials").fetchone()[0] == 2
    assert monitor.journal_trials(path) == 2


def test_an_empty_journal_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "p__m.jsonl"
    path.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty journal"):
        registry.import_journal(registry.connect(tmp_path / "r.sqlite3"), path, "B")


def test_a_failed_import_leaves_no_partial_rows(tmp_path: Path) -> None:
    good, bad = tmp_path / "p__good.json", tmp_path / "p__bad.json"
    _evaluation(good, "p", "good")
    bad.write_text(
        json.dumps({"problem": "p", "runs": {"x|B|0": {}, "broken": {}}}), encoding="utf-8"
    )
    db = registry.connect(tmp_path / "r.sqlite3")
    registry.import_evaluation(db, good)
    with pytest.raises(ValueError):
        registry.import_evaluation(db, bad)
    assert db.execute("SELECT COUNT(*) FROM evaluation_runs").fetchone()[0] == 4
    assert db.execute("SELECT COUNT(*) FROM sources").fetchone()[0] == 1


def test_a_transaction_that_raises_is_rolled_back(tmp_path: Path) -> None:
    db = registry.connect(tmp_path / "r.sqlite3")
    with pytest.raises(RuntimeError), registry.transaction(db):
        db.execute("INSERT INTO sources VALUES ('x', 'journal', 'abc', 'now')")
        raise RuntimeError("injected")
    assert db.execute("SELECT COUNT(*) FROM sources").fetchone()[0] == 0


def test_reconcile_names_complete_incomplete_missing_and_unplanned(tmp_path: Path) -> None:
    journals = tmp_path / "j"
    journals.mkdir()
    _journal(journals / "p__done.jsonl", "p", "done", [0.1, 0.2])
    _journal(journals / "p__half.jsonl", "p", "half", [0.1])
    _journal(journals / "p__extra.jsonl", "p", "extra", [0.1])
    db = registry.connect(tmp_path / "r.sqlite3")
    registry.build(db, [("L", journals)])
    found = registry.reconcile(db, "L", {("p", "done"): 2, ("p", "half"): 2, ("p", "gone"): 2})
    assert [e["model"] for e in found["complete"]] == ["done"]
    assert [e["model"] for e in found["incomplete"]] == ["half"]
    assert [e["model"] for e in found["missing"]] == ["gone"]
    assert [e["model"] for e in found["unplanned"]] == ["extra"]


def test_a_backup_is_consistent_and_a_damaged_one_is_detected(tmp_path: Path) -> None:
    journals = tmp_path / "j"
    journals.mkdir()
    _journal(journals / "p__m.jsonl", "p", "m", [0.3])
    db = registry.connect(tmp_path / "r.sqlite3")
    registry.build(db, [("B", journals)])
    made = registry.backup(db, tmp_path / "backups")
    path = Path(made["path"])
    assert registry.verify_backup(path, made["sha256"])
    copy = sqlite3.connect(path)
    assert copy.execute("SELECT COUNT(*) FROM trials").fetchone()[0] == 1
    copy.close()
    assert db.execute("SELECT COUNT(*) FROM backups").fetchone()[0] == 1
    data = bytearray(path.read_bytes())
    data[200] ^= 0xFF
    path.write_bytes(bytes(data))
    assert not registry.verify_backup(path, made["sha256"])
    assert not registry.verify_backup(tmp_path / "absent.sqlite3", made["sha256"])


# ---------------------------------------------------------------- assignments


def test_challengers_are_the_best_of_each_other_family_in_validation_order() -> None:
    validation = {
        "sarima": 0.1,
        "ar": 0.15,
        "gru": 0.2,
        "lstm": 0.18,
        "ridge": 0.3,
        "persistence": 0.5,
    }
    assert assign.challengers(validation, "sarima") == ["lstm", "ridge", "persistence"]
    assert assign.challengers(validation, "sarima", limit=1) == ["lstm"]


@pytest.mark.parametrize(
    ("track", "basic", "decision", "expected"),
    [
        ("N", False, "better", "provisional"),
        ("E", False, "better", "experimental"),
        ("N", False, "inconclusive", "basic_rule_only"),
        ("N", False, "worse", "basic_rule_only"),
        ("N", True, None, "basic_rule_only"),
    ],
)
def test_status_follows_the_protocol(
    track: str, basic: bool, decision: str | None, expected: str
) -> None:
    assert assign.status_of(track, basic, decision) == expected


def test_ranks_share_ties_and_put_missing_values_last() -> None:
    assert assign._ranks([0.3, None, 0.1, 0.3]).tolist() == [2.5, 4.0, 1.0, 2.5]


def test_the_weight_grid_covers_the_simplex() -> None:
    grid = assign.weight_grid()
    assert len(grid) == 286  # compositions of 10 into 4 parts
    assert all(abs(sum(v) - 1) < 1e-9 and min(v) >= 0 for v in grid)


def _table() -> dict[str, dict[str, float | None]]:
    return {
        "accurate": {"loss": 0.1, "seed_spread": 0.02, "fit_time": 100.0, "coverage_error": 0.01},
        "cheap": {"loss": 0.5, "seed_spread": 0.0, "fit_time": 0.01, "coverage_error": 0.1},
        "dominated": {"loss": 0.6, "seed_spread": 0.05, "fit_time": 200.0, "coverage_error": None},
    }


def test_ranking_pareto_front_and_sensitivity() -> None:
    table = _table()
    assert assign.rank(table, assign.PROFILES["forecasting"])[0] == "accurate"
    only_cost = {"loss": 0.0, "seed_spread": 0.0, "fit_time": 1.0, "coverage_error": 0.0}
    assert assign.rank(table, only_cost)[0] == "cheap"
    assert assign.pareto(table, "loss", "fit_time") == ["accurate", "cheap"]
    shares = assign.sensitivity(table)
    assert abs(sum(shares.values()) - 1) < 1e-9 and "dominated" not in shares


def _synthetic(tmp_path: Path) -> dict[str, object]:
    rng = np.random.default_rng(3)
    months = 120
    series = {
        "persistence": 1.0 + 0.1 * rng.standard_normal(months),
        "gru": 0.6 + 0.1 * rng.standard_normal(months),
        "ridge": 0.62 + 0.1 * rng.standard_normal(months),
        "vqc": 1.4 + 0.1 * rng.standard_normal(months),
    }
    validation = {"persistence": 0.9, "gru": 0.5, "ridge": 0.55, "vqc": 1.2}
    record = {
        n: {"test_loss": float(v.mean()), "seed_loss_sd": 0.01, "coverage90": 0.88}
        for n, v in series.items()
    }
    costs = {n: {"fit_seconds": 1.0 + i} for i, n in enumerate(series)}
    selection = tmp_path / "selection"
    selection.mkdir()
    (selection / "n2_volatility__gru.json").write_text(json.dumps({"B": {"params": {"width": 8}}}))
    return {
        "monthly": lambda name: series[name],
        "basic": "persistence",
        "validation": validation,
        "record": record,
        "costs": costs,
        "selection": selection,
        "resamples": 500,
    }


def test_a_problem_assignment_on_a_synthetic_panel(tmp_path: Path) -> None:
    entry_ = assign.problem_assignment("n2_volatility", **_synthetic(tmp_path))  # type: ignore[arg-type]
    assert entry_["champion"] == "gru" and entry_["champion_family"] == "deep"
    assert entry_["champion_hyperparameters"] == {"width": 8}
    assert entry_["against_basic_rule"]["gru"]["decision"] == "better"
    assert entry_["rejected"] == ["vqc"]
    assert [c["model"] for c in entry_["challengers"]] == ["ridge", "persistence", "vqc"]
    [done] = assign.finish([entry_])
    assert done["status"] == "provisional"
    assert done["champion_against_basic"]["decision"] == "better"


def test_a_basic_rule_champion_gets_basic_rule_only(tmp_path: Path) -> None:
    inputs = _synthetic(tmp_path)
    inputs["validation"] = {"persistence": 0.1, "gru": 0.5, "ridge": 0.55, "vqc": 1.2}
    entry_ = assign.problem_assignment("e_volatility", **inputs)  # type: ignore[arg-type]
    [done] = assign.finish([entry_])
    assert done["champion"] == "persistence" and done["status"] == "basic_rule_only"
    assert "champion_against_basic" not in done
    assert assign._hyperparameters("e_volatility", "persistence", tmp_path) is None
    assert assign._hyperparameters("e_volatility", "gru", tmp_path) == "not recorded"


def test_versions_are_added_never_edited_and_the_same_evidence_is_not_added_twice(
    tmp_path: Path,
) -> None:
    entry_ = assign.finish([assign.problem_assignment("n2_volatility", **_synthetic(tmp_path))])  # type: ignore[arg-type]
    output = tmp_path / "out"
    first = assign.write(entry_, output=output, source="s", note="n")
    assert first["active"] == "1" and len(first["versions"]) == 1
    again = assign.write(entry_, output=output, source="s", note="n")
    assert len(again["versions"]) == 1
    second = assign.write(entry_, output=output, source="track L", note="n2")
    assert second["active"] == "2" and second["versions"]["1"] == first["versions"]["1"]
    assert (output / "results" / "assignment_v2.json").is_file()
    rows = {(r["task"], r["problem"]): r for r in second["versions"]["2"]["matrix"]}
    assert rows[("volatility", "n2_volatility")]["champion"] == "gru"
    assert rows[("exchange_rate", None)]["status"] == "insufficient_evidence"


# ---------------------------------------------------------------- router


def _manifest(status: str = "provisional") -> dict[str, object]:
    return {
        "active": "1",
        "history": [{"action": "add", "version": "1", "previous": None}],
        "versions": {
            "1": {
                "source": "s",
                "note": "n",
                "detail": "results/assignment_v1.json",
                "assignments": {
                    "n2_volatility": {
                        "status": status,
                        "champion": "gru",
                        "champion_family": "deep",
                        "basic_rule": "persistence",
                        "challengers": ["xgboost"],
                        "rejected": [],
                        "hyperparameters": None,
                    }
                },
                "matrix": [],
            }
        },
    }


def test_the_router_returns_the_champion_or_a_named_challenger() -> None:
    answer = router.route("volatility", problem="n2_volatility", manifest=_manifest())
    assert answer.available and answer.model == "gru" and answer.family == "deep"
    asked = router.route(
        "volatility", problem="n2_volatility", challenger="xgboost", manifest=_manifest()
    )
    assert asked.model == "xgboost" and "challenger" in asked.reason
    with pytest.raises(ValueError, match="not a listed challenger"):
        router.route("volatility", problem="n2_volatility", challenger="lstm", manifest=_manifest())


def test_the_router_never_substitutes_a_model() -> None:
    basic = router.route(
        "volatility", problem="n2_volatility", manifest=_manifest("basic_rule_only")
    )
    assert not basic.available and basic.evidence["basic_rule"] == "persistence"
    exploratory = router.route(
        "volatility", problem="n2_volatility", manifest=_manifest("experimental")
    )
    assert not exploratory.available and exploratory.status == "insufficient_evidence"
    allowed = router.route(
        "volatility",
        problem="n2_volatility",
        allow_experimental=True,
        manifest=_manifest("experimental"),
    )
    assert allowed.model == "gru"
    none = router.route("exchange_rate", manifest=_manifest())
    assert not none.available and none.status == "insufficient_evidence"
    unassigned = router.route("volatility", problem="e_volatility", manifest=_manifest())
    assert not unassigned.available
    with pytest.raises(ValueError, match="does not measure"):
        router.route("volatility", problem="n1_inflation", manifest=_manifest())
    with pytest.raises(KeyError, match="unknown task"):
        router.route("astrology", manifest=_manifest())


def test_promote_and_rollback_are_recorded(tmp_path: Path) -> None:
    path = tmp_path / "assignments.json"
    book = _manifest()
    book["versions"]["2"] = book["versions"]["1"]  # type: ignore[index]
    path.write_text(json.dumps(book), encoding="utf-8")
    assert router.promote("2", path)["active"] == "2"
    back = router.rollback(path)
    assert back["active"] == "1"
    assert [h["action"] for h in back["history"]] == ["add", "promote", "rollback"]
    with pytest.raises(KeyError):
        router.promote("9", path)
    fresh = tmp_path / "fresh.json"
    fresh.write_text(json.dumps(_manifest()), encoding="utf-8")
    with pytest.raises(ValueError, match="nothing to roll back"):
        router.rollback(fresh)


def test_a_missing_or_broken_manifest_is_reported(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        router.load(tmp_path / "none.json")
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps({"active": "3", "versions": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="active version"):
        router.load(broken)


# ---------------------------------------------------------------- monitor


def test_the_monitor_tells_finished_running_stale_and_pending_apart(tmp_path: Path) -> None:
    journals, selected, later = tmp_path / "j", tmp_path / "s", tmp_path / "s3000"
    for d in (journals, selected, later):
        d.mkdir()
    plan = {
        "jobs": [
            {"stage": 0, "problem": "p", "model": "done", "trials": 4, "track_b_seconds": 30.0},
            {"stage": 1, "problem": "p", "model": "busy", "trials": 4, "track_b_seconds": 30.0},
            {"stage": 1, "problem": "p", "model": "stuck", "trials": 4, "track_b_seconds": 30.0},
            {"stage": 2, "problem": "p", "model": "later", "trials": 4, "track_b_seconds": 30.0},
            {"stage": 3, "problem": "p", "model": "done", "trials": 8, "track_b_seconds": 30.0},
        ]
    }
    _journal(journals / "p__done.jsonl", "p", "done", [0.1] * 4)
    (selected / "p__done.json").write_text("{}")
    _journal(journals / "p__busy.jsonl", "p", "busy", [0.1] * 2)
    _journal(journals / "p__stuck.jsonl", "p", "stuck", [0.1])
    old = time.time() - 2 * monitor.STALE_SECONDS
    os.utime(journals / "p__stuck.jsonl", (old, old))
    dirs = {0: selected, 1: selected, 2: selected, 3: later}
    found = monitor.status(plan, dirs, journals, workers=2, started=time.time() - 3600)
    assert (found["finished"], found["running"], found["stale"], found["pending"]) == (1, 1, 1, 2)
    assert found["trials_recorded"] == 7
    # done 4 of 4 + busy 2 of 4 + stuck 1 of 4 against 4 + 4 + 4 + 4 + (8 - 4) planned draws
    assert found["work_done_share"] == pytest.approx((4 + 2 + 1) / 20)
    assert found["estimate"]["kind"].startswith("estimate")
    assert "remaining_hours_from_observed_rate" in found["estimate"]
    assert "disk_free_gb" in found["resources"]


# ---------------------------------------------------------------- the recorded result


def test_every_requested_task_is_registered_once_with_a_known_status() -> None:
    ids = [t.id for t in tasks.TASKS]
    assert len(ids) == len(set(ids)) == 24
    assert all(t.status in tasks.STATUSES for t in tasks.TASKS)
    assert all(bool(t.problems) == (t.status == tasks.BENCHMARKED) for t in tasks.TASKS)
    assert tasks.problems_of("volatility") == ("n2_volatility", "e_volatility")


def test_the_recorded_champions_are_the_validation_minima() -> None:
    manifest = router.load(RECORDED / "assignments.json")
    chosen = json.loads(CHAMPIONS.read_text(encoding="utf-8"))
    for problem, entry_ in manifest["versions"]["1"]["assignments"].items():
        losses = chosen[problem]["validation_losses"]
        assert entry_["champion"] == min(losses, key=lambda n: (losses[n], n))
        assert entry_["status"] in ("provisional", "experimental", "basic_rule_only")


def test_the_recorded_matrix_document_is_what_the_generator_writes(tmp_path: Path) -> None:
    manifest = router.load(RECORDED / "assignments.json")
    info = manifest["versions"][manifest["active"]]
    detail = json.loads((RECORDED / info["detail"]).read_text(encoding="utf-8"))
    expected = documents.render(manifest, detail)
    assert (RECORDED / "ASSIGNMENT_MATRIX.md").read_text(encoding="utf-8") == expected
    for name in ("assignments.json", info["detail"]):
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text((RECORDED / name).read_text(encoding="utf-8"), encoding="utf-8")
    assert documents.main(tmp_path) == 0
    assert (tmp_path / "ASSIGNMENT_MATRIX.md").read_text(encoding="utf-8") == expected
    recorded = (RECORDED / "MODEL_TAXONOMY.md").read_text(encoding="utf-8")
    assert (tmp_path / "MODEL_TAXONOMY.md").read_text(encoding="utf-8") == recorded


def test_the_command_line_routes_and_prints_the_matrix(capsys: pytest.CaptureFixture[str]) -> None:
    assert entry.main(["route", "exchange_rate"]) == 3
    assert "insufficient_evidence" in capsys.readouterr().out
    assert entry.main(["route", "volatility", "--problem", "n2_volatility"]) == 0
    assert '"model": "lstm"' in capsys.readouterr().out  # version 2, from Track L
    assert entry.main(["matrix"]) == 0
    assert "nothing is approved" in capsys.readouterr().out


def test_the_registry_and_status_commands_write_only_where_they_are_told(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from prometheus.arena.v2 import large, study

    monkeypatch.setattr(entry, "REGISTRY", tmp_path / "registry.sqlite3")
    monkeypatch.setattr(entry, "BACKUPS", tmp_path / "backups")
    monkeypatch.setattr(study, "WORK", tmp_path / "work")
    monkeypatch.setattr(large, "CHECKPOINTS", tmp_path / "work" / "search_large")
    monkeypatch.setattr(large, "SELECTION_L", tmp_path / "selection_large")
    monkeypatch.setattr(large, "SELECTION_L3000", tmp_path / "selection_large_3000")
    assert entry.main(["registry", "--backup"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["track_L"]["missing"] == len({(j["problem"], j["model"]) for j in _plan()})
    assert registry.verify_backup(Path(out["backup"]["path"]), out["backup"]["sha256"])
    assert entry.main(["status", "--workers", "4"]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["jobs"] == len(_plan()) and status["work_done_share"] == 0.0


def _plan() -> list[dict[str, object]]:
    plan = ROOT / "docs" / "arena_v2" / "manifests" / "large_plan.json"
    jobs: list[dict[str, object]] = json.loads(plan.read_text(encoding="utf-8"))["jobs"]
    return jobs


def test_the_assign_command_adds_a_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    computed = assign.finish([assign.problem_assignment("n2_volatility", **_synthetic(tmp_path))])  # type: ignore[arg-type]
    monkeypatch.setattr(assign, "compute", lambda: computed)
    recorded = sorted(p.name for p in (RECORDED / "results").iterdir())
    manifest = (RECORDED / "assignments.json").read_bytes()
    defaults = dict(assign.write.__kwdefaults__ or {})
    monkeypatch.setattr(assign.write, "__kwdefaults__", defaults | {"output": tmp_path / "out"})
    assert entry.main(["assign"]) == 0
    assert "n2_volatility    provisional" in capsys.readouterr().out
    assert (tmp_path / "out" / "assignments.json").is_file()
    # the recorded manifest and its results are left alone
    assert sorted(p.name for p in (RECORDED / "results").iterdir()) == recorded
    assert (RECORDED / "assignments.json").read_bytes() == manifest


# ---------------------------------------------------------------- downloads (no network)


def test_downloads_are_recorded_once_and_the_token_never_reaches_the_command_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from prometheus.selection import fetch

    calls: list[tuple[list[str], bytes | None]] = []

    def fake(command: object, stdin: bytes | None) -> int:
        argv = list(command)  # type: ignore[call-overload]
        calls.append((argv, stdin))
        target = Path(argv[argv.index("-o") + 1])
        payload = (
            {"status": "REQUEST_SUCCEEDED"} if "api.bls.gov" in argv[-1] else {"x": len(calls)}
        )
        target.write_text(json.dumps(payload), encoding="utf-8")
        return 0

    monkeypatch.setenv("KAGGLE_API_TOKEN", "KGAT_test_secret")
    manifest = tmp_path / "manifest.json"
    assert fetch.main([], directory=tmp_path / "data", manifest=manifest, run=fake, pause=0) == 0
    files = json.loads(manifest.read_text())["files"]
    assert len(files) == len(fetch.SOURCES) + 3  # BLS PPI, BLS CPI and the bundled FOMC pages
    assert all(len(v["sha256"]) == 64 and v["licence"] for v in files.values())
    assert not any("KGAT_test_secret" in " ".join(argv) for argv, _ in calls)
    assert any(stdin and b"KGAT_test_secret" in stdin for _, stdin in calls)
    assert "KGAT" not in manifest.read_text()
    before = len(calls)
    assert fetch.main([], directory=tmp_path / "data", manifest=manifest, run=fake, pause=0) == 0
    assert len(calls) == before  # nothing fetched twice
    assert "files recorded" in capsys.readouterr().out
    imf = [stdin for argv, stdin in calls if "api.imf.org" in argv[-1]]
    assert len(imf) == 3 and all(stdin and stdin.startswith(b"Accept: ") for stdin in imf)
    fomc = [argv[-1] for argv, _ in calls if "fomchistorical" in argv[-1]]
    assert len(fomc) == fetch.FOMC_YEARS[1] - fetch.FOMC_YEARS[0] + 1
    with zipfile.ZipFile(tmp_path / "data" / "frb_fomc_historical_pages.zip") as bundle:
        assert len(bundle.namelist()) == len(fomc)
    assert not list((tmp_path / "data").glob("*.partial"))


def test_cpi_and_rate_inputs_stop_before_the_confirmatory_prospective_windows() -> None:
    """CPI after 2026-10 is reserved by docs/CONFIRMATORY_PROTOCOL.md; track T never holds it."""
    from prometheus.selection import fetch

    assert fetch.CPI_YEARS[1] <= 2025  # whole years: 2026 would reach into the reserved months

    capped = [s for s in fetch.SOURCES if "PRICES" in s.url or "FINMARK" in s.url]
    assert len(capped) == 2
    assert all("endPeriod=2020-12" in s.url for s in capped)
    assert not any("PRICES" in s.url for s in fetch.SOURCES if s not in capped)


def test_a_failed_download_leaves_no_file_and_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from prometheus.selection import fetch

    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    manifest = tmp_path / "manifest.json"
    code = fetch.main(
        [
            "pastor_stambaugh_liquidity.txt",
            "kaggle_fdic_bank_failures.zip",
            "frb_fomc_historical_pages.zip",
        ],
        directory=tmp_path,
        manifest=manifest,
        run=lambda command, stdin: 22,
        pause=0,
    )
    assert code == 1
    assert json.loads(manifest.read_text())["files"] == {}
    assert (
        not list(tmp_path.glob("*.partial"))
        and not (tmp_path / "pastor_stambaugh_liquidity.txt").exists()
        and not (tmp_path / "fomc_pages.partial").exists()
    )
