"""Progress of a planned search, read from its own files; it never signals or changes the search.

Planned, finished, running and pending jobs come from the plan (`manifests/large_plan.json`), the
selection files the search writes when a job ends, and the journals it appends to per trial. The
remaining time is an **estimate**: the plan's measured cost of each job (its track B search time,
scaled by the number of draws) minus the share already drawn, divided by the number of workers.
Resource readings come from the operating system and are left out where it does not offer them.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

STALE_SECONDS = 6 * 3600


def journal_trials(path: Path) -> int:
    """Finished trials in a journal (line 1 is its stamp; a line cut short is not counted)."""
    if not path.is_file():
        return 0
    count = 0
    for line in path.read_text(encoding="utf-8").splitlines()[1:]:
        try:
            json.loads(line)
        except json.JSONDecodeError:
            break
        count += 1
    return count


def job_state(
    job: Mapping[str, Any], selection_dirs: Mapping[int, Path], journals: Path, now: float
) -> dict[str, Any]:
    stage, problem, model = int(job["stage"]), job["problem"], job["model"]
    selection = selection_dirs[stage] / f"{problem}__{model}.json"
    journal = journals / f"{problem}__{model}.jsonl"
    trials = journal_trials(journal)
    previous = int(job.get("previous_trials", 0))
    if selection.is_file():
        state = "finished"
    elif trials > previous:
        age = now - journal.stat().st_mtime
        state = "stale" if age > STALE_SECONDS else "running"
    else:
        state = "pending"
    share = (
        1.0 if state == "finished" else max(0.0, (trials - previous) / (job["trials"] - previous))
    )
    return {
        "stage": stage,
        "problem": problem,
        "model": model,
        "state": state,
        "trials": trials,
        "planned": int(job["trials"]),
        "share_done": min(share, 1.0),
    }


def cost(job: Mapping[str, Any]) -> float:
    """Planned seconds of one thread for the job's new draws."""
    previous = int(job.get("previous_trials", 0))
    return float(job["track_b_seconds"]) * (int(job["trials"]) - previous) / 30


def resources(path: Path) -> dict[str, Any]:
    while not path.exists():  # the search may not have made its directory yet
        path = path.parent
    disk = shutil.disk_usage(path)
    reading: dict[str, Any] = {"disk_free_gb": round(disk.free / 1e9, 1)}
    try:
        reading["load_average_1m"] = round(os.getloadavg()[0], 2)
    except OSError:
        pass
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        fields = dict(
            line.split(":", 1) for line in meminfo.read_text().splitlines() if ":" in line
        )
        if "MemAvailable" in fields:
            reading["memory_available_gb"] = round(int(fields["MemAvailable"].split()[0]) / 1e6, 1)
    zones = sorted(Path("/sys/class/thermal").glob("thermal_zone*/temp"))
    temperatures = []
    for zone in zones:
        try:
            temperatures.append(int(zone.read_text().strip()) / 1000)
        except (OSError, ValueError):
            continue
    if temperatures:
        reading["highest_thermal_zone_c"] = max(temperatures)
    return reading


def status(
    plan: Mapping[str, Any],
    selection_dirs: Mapping[int, Path],
    journals: Path,
    *,
    workers: int,
    started: float | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    moment = time.time() if now is None else now
    jobs: Sequence[Mapping[str, Any]] = plan["jobs"]
    previous: dict[tuple[str, str], int] = {}
    enriched = []
    for job in jobs:  # a later stage of the same search starts where the earlier one ended
        key = (job["problem"], job["model"])
        enriched.append(dict(job) | {"previous_trials": previous.get(key, 0)})
        previous[key] = int(job["trials"])
    states = [job_state(j, selection_dirs, journals, moment) for j in enriched]
    counts = {
        s: sum(1 for x in states if x["state"] == s)
        for s in ("finished", "running", "stale", "pending")
    }
    total = sum(cost(j) for j in enriched)
    done = sum(cost(j) * s["share_done"] for j, s in zip(enriched, states, strict=True))
    estimate: dict[str, Any] = {
        "kind": "estimate from the plan's measured job costs",
        "remaining_hours": round((total - done) / 3600 / workers, 1),
    }
    if started is not None and done > 0:
        elapsed = moment - started
        estimate["remaining_hours_from_observed_rate"] = round(
            elapsed * (total - done) / done / 3600, 1
        )
    return {
        "jobs": len(states),
        **counts,
        "work_done_share": round(done / total, 4) if total else 1.0,
        "trials_recorded": sum(journal_trials(p) for p in journals.glob("*.jsonl")),
        "estimate": estimate,
        "resources": resources(journals),
        "stale_after_hours": STALE_SECONDS / 3600,
        "running_jobs": [s for s in states if s["state"] in ("running", "stale")],
    }
