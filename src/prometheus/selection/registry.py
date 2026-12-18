"""One SQLite file holding every recorded search trial and evaluation of the second model arena.

The search journals and evaluation files stay the evidence; this registry is an index rebuilt
from them, read-only towards them. Importing twice changes nothing (each row has a natural unique
key), each source file is imported in one transaction, and a file whose checksum has changed is
re-imported in place of the old rows. `reconcile` compares the registry with the plan and the
files: complete, incomplete (fewer trials than planned: still running, waiting for a later
stage, or interrupted; `monitor` tells these apart from the files' ages) and missing searches.
`backup` writes a consistent copy with SQLite's backup API, checks it, and records its SHA-256.

Optimisation draws (trials), seeds and test months are kept apart: a trial is a draw of a search,
an evaluation run is one seed of one refit, and test months live in the arena's own results.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (
    path TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    imported_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS searches (
    track TEXT NOT NULL,
    problem TEXT NOT NULL,
    model TEXT NOT NULL,
    stamp TEXT NOT NULL,
    source TEXT NOT NULL REFERENCES sources(path),
    trials INTEGER NOT NULL,
    PRIMARY KEY (track, problem, model)
);
CREATE TABLE IF NOT EXISTS trials (
    track TEXT NOT NULL,
    problem TEXT NOT NULL,
    model TEXT NOT NULL,
    number INTEGER NOT NULL,
    params TEXT NOT NULL,
    validation_loss REAL,
    seconds REAL,
    parameters INTEGER,
    status TEXT NOT NULL,
    PRIMARY KEY (track, problem, model, number)
);
CREATE TABLE IF NOT EXISTS evaluation_runs (
    problem TEXT NOT NULL,
    model TEXT NOT NULL,
    run TEXT NOT NULL,
    track TEXT NOT NULL,
    seed INTEGER NOT NULL,
    validation_loss REAL,
    fit_seconds REAL,
    parameters INTEGER,
    best_epoch INTEGER,
    epochs INTEGER,
    stop TEXT,
    source TEXT NOT NULL REFERENCES sources(path),
    PRIMARY KEY (problem, model, run)
);
CREATE TABLE IF NOT EXISTS backups (
    path TEXT PRIMARY KEY,
    sha256 TEXT NOT NULL,
    made_at TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, isolation_level=None)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute("PRAGMA synchronous=FULL")
    connection.executescript(SCHEMA)
    return connection


@contextmanager
def transaction(connection: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    connection.execute("BEGIN IMMEDIATE")
    try:
        yield connection
    except BaseException:
        connection.execute("ROLLBACK")
        raise
    connection.execute("COMMIT")


def _unchanged(connection: sqlite3.Connection, path: Path, digest: str) -> bool:
    row = connection.execute("SELECT sha256 FROM sources WHERE path = ?", (str(path),)).fetchone()
    return row is not None and row[0] == digest


def _read_journal(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """(stamp, trials); a last line cut short by a stop is left out, as the search itself does."""
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            break
    if not records:
        raise ValueError(f"{path}: empty journal")
    return records[0], records[1:]


def import_journal(connection: sqlite3.Connection, path: Path, track: str) -> bool:
    """Import one search journal; False if it was already imported unchanged."""
    digest = sha256(path)
    if _unchanged(connection, path, digest):
        return False
    stamp, trials = _read_journal(path)
    problem, model = stamp["problem"], stamp["model"]
    with transaction(connection):
        connection.execute(
            "DELETE FROM trials WHERE track = ? AND problem = ? AND model = ?",
            (track, problem, model),
        )
        connection.execute(
            "INSERT OR REPLACE INTO sources VALUES (?, 'journal', ?, ?)",
            (str(path), digest, _now()),
        )
        connection.execute(
            "INSERT OR REPLACE INTO searches VALUES (?, ?, ?, ?, ?, ?)",
            (track, problem, model, json.dumps(stamp, sort_keys=True), str(path), len(trials)),
        )
        connection.executemany(
            "INSERT INTO trials VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    track,
                    problem,
                    model,
                    int(t["number"]),
                    json.dumps(t.get("params", {}), sort_keys=True),
                    t.get("validation_loss"),
                    t.get("seconds"),
                    t.get("parameters"),
                    "complete" if t.get("validation_loss") is not None else "failed",
                )
                for t in trials
            ],
        )
    return True


def import_evaluation(connection: sqlite3.Connection, path: Path) -> bool:
    """Import one evaluation file (every seed of every track of one model on one problem)."""
    digest = sha256(path)
    if _unchanged(connection, path, digest):
        return False
    record = json.loads(path.read_text(encoding="utf-8"))
    problem = record["problem"]
    rows = []
    for run, value in record["runs"].items():
        key, track, seed = run.rsplit("|", 2)
        rows.append(
            (
                problem,
                key,
                run,
                track,
                int(seed),
                value.get("validation_loss"),
                value.get("fit_seconds"),
                value.get("parameters"),
                value.get("best_epoch"),
                value.get("epochs"),
                value.get("stop"),
                str(path),
            )
        )
    with transaction(connection):
        connection.execute("DELETE FROM evaluation_runs WHERE source = ?", (str(path),))
        connection.execute(
            "INSERT OR REPLACE INTO sources VALUES (?, 'evaluation', ?, ?)",
            (str(path), digest, _now()),
        )
        connection.executemany(
            "INSERT OR REPLACE INTO evaluation_runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
    return True


def build(
    connection: sqlite3.Connection,
    journals: Iterable[tuple[str, Path]],
    evaluations: Path | None = None,
) -> dict[str, int]:
    """Import every journal (track, directory) and every evaluation file; count what changed."""
    counts = {"journals": 0, "journals_unchanged": 0, "evaluations": 0, "evaluations_unchanged": 0}
    for track, directory in journals:
        for path in sorted(directory.glob("*.jsonl")):
            key = "journals" if import_journal(connection, path, track) else "journals_unchanged"
            counts[key] += 1
    if evaluations is not None:
        for path in sorted(evaluations.glob("*.json")):
            changed = import_evaluation(connection, path)
            counts["evaluations" if changed else "evaluations_unchanged"] += 1
    return counts


def reconcile(
    connection: sqlite3.Connection, track: str, planned: dict[tuple[str, str], int]
) -> dict[str, list[dict[str, Any]]]:
    """Compare a track's searches with its plan: complete, incomplete, missing and unplanned."""
    found = {
        (p, m): n
        for p, m, n in connection.execute(
            "SELECT problem, model, trials FROM searches WHERE track = ?", (track,)
        )
    }
    result: dict[str, list[dict[str, Any]]] = {
        "complete": [],
        "incomplete": [],
        "missing": [],
        "unplanned": [],
    }
    for (problem, model), target in sorted(planned.items()):
        have = found.get((problem, model))
        entry = {"problem": problem, "model": model, "planned": target, "trials": have or 0}
        if have is None:
            result["missing"].append(entry)
        elif have >= target:
            result["complete"].append(entry)
        else:
            result["incomplete"].append(entry)
    for problem, model in sorted(set(found) - set(planned)):
        result["unplanned"].append(
            {"problem": problem, "model": model, "trials": found[(problem, model)]}
        )
    return result


def backup(connection: sqlite3.Connection, directory: Path) -> dict[str, str]:
    """A consistent copy of the registry, checked with `integrity_check`, and its SHA-256."""
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    target = directory / f"registry-{stamp}.sqlite3"
    partial = target.with_suffix(".partial")
    copy = sqlite3.connect(partial)
    try:
        connection.backup(copy)
        status = copy.execute("PRAGMA integrity_check").fetchone()[0]
    finally:
        copy.close()
    if status != "ok":
        partial.unlink()
        raise RuntimeError(f"backup failed its integrity check: {status}")
    partial.replace(target)
    digest = sha256(target)
    with transaction(connection):
        connection.execute("INSERT INTO backups VALUES (?, ?, ?)", (str(target), digest, _now()))
    return {"path": str(target), "sha256": digest}


def verify_backup(path: Path, digest: str) -> bool:
    """True if the file still has its recorded checksum and passes SQLite's integrity check."""
    if not path.is_file() or sha256(path) != digest:
        return False
    copy = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        return bool(copy.execute("PRAGMA integrity_check").fetchone()[0] == "ok")
    finally:
        copy.close()


def summary(connection: sqlite3.Connection) -> dict[str, Any]:
    """Counts per track and family-free totals, for reports and the monitor."""
    tracks = {
        track: {"searches": searches, "trials": trials}
        for track, searches, trials in connection.execute(
            "SELECT track, COUNT(*), SUM(trials) FROM searches GROUP BY track ORDER BY track"
        )
    }
    failed = connection.execute("SELECT COUNT(*) FROM trials WHERE status = 'failed'").fetchone()[0]
    runs = connection.execute("SELECT COUNT(*) FROM evaluation_runs").fetchone()[0]
    return {"tracks": tracks, "failed_trials": failed, "evaluation_runs": runs}
