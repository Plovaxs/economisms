"""`python -m prometheus.selection <stage>`.

registry   rebuild the SQLite index of every search trial and evaluation, reconcile Track L with
           its plan, and write a checked backup (`--backup`)
assign     compute the task-to-model assignments and add a version to the manifest
status     progress of the Track L search, read from its files (an estimate, not a promise)
route      which model for a task: `route inflation --problem n1_inflation`
matrix     print the active assignment matrix
panels     build the track T panels, check them for look-ahead and write their manifests
           (split dates, counts, channels; no data values): `panels T01 T02` or all built ones
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from prometheus.selection import router, tasks

WORK = Path(__file__).resolve().parents[3] / "arena_v2_work"
REGISTRY = WORK / "registry.sqlite3"
BACKUPS = WORK / "registry_backups"


def _registry(backup: bool) -> int:
    from prometheus.arena.v2 import large, study
    from prometheus.selection import registry

    connection = registry.connect(REGISTRY)
    counts = registry.build(
        connection,
        [("B", study.WORK / "search"), ("L", large.CHECKPOINTS)],
        study.WORK / "evaluation",
    )
    plan = json.loads(large.PLAN.read_text(encoding="utf-8"))
    planned: dict[tuple[str, str], int] = {}
    for job in plan["jobs"]:
        key = (job["problem"], job["model"])
        planned[key] = max(planned.get(key, 0), int(job["trials"]))
    check = registry.reconcile(connection, "L", planned)
    out = {
        "imported": counts,
        "summary": registry.summary(connection),
        "track_L": {k: len(v) for k, v in check.items()},
    }
    if backup:
        out["backup"] = registry.backup(connection, BACKUPS)
    print(json.dumps(out, indent=1))
    return 0


def _assign() -> int:
    from prometheus.selection import assign

    per_problem = assign.compute()
    manifest = assign.write(
        per_problem,
        source="arena_v2 track B (docs/arena_v2/manifests/champions.json)",
        note="Version 1: main study, 30 draws per search. Descriptive; test windows had been read.",
    )
    print(f"active version {manifest['active']}")
    for entry in per_problem:
        print(f"  {entry['problem']:<16} {entry['status']:<16} champion {entry['champion']}")
    return 0


def _status(workers: int) -> int:
    from prometheus.arena.v2 import large
    from prometheus.selection import monitor

    plan = json.loads(large.PLAN.read_text(encoding="utf-8"))
    dirs = {stage: large.directory_of(stage) for stage in (0, 1, 2, 3)}
    print(json.dumps(monitor.status(plan, dirs, large.CHECKPOINTS, workers=workers), indent=1))
    return 0


def _route(task: str, problem: str | None, experimental: bool) -> int:
    answer = router.route(task, problem=problem, allow_experimental=experimental)
    print(json.dumps(answer.__dict__, indent=1))
    return 0 if answer.available else 3


def _matrix() -> int:
    manifest = router.load()
    version = manifest["versions"][manifest["active"]]
    print(f"version {manifest['active']}: {version['note']}")
    for row in version["matrix"]:
        model = row.get("champion") or "-"
        print(f"  {row['task']:<22} {str(row['problem']):<16} {row['status']:<22} {model}")
    print(f"{len(tasks.TASKS)} tasks. Research evidence only; nothing is approved for use.")
    return 0


def _panels(ids: Sequence[str], write: bool) -> int:
    from prometheus.selection import panels

    for panel_id in ids or sorted(panels.BUILDERS) + sorted(panels.OTHERS):
        if panel_id in panels.OTHERS:
            entry = panels.OTHERS[panel_id](write=write)
            print(f"{panel_id} {entry.get('kind', '')}: samples {entry['samples']}")
            continue
        panel, raw = panels.build(panel_id)
        panels.check_and_record(panel, raw, write=write)
        split, problem = panel.split, panel.problem
        head = f"{panel.id} {problem.name:<18} series {len(problem.series_names):>3}  "
        if isinstance(split, panels.core.Split):
            print(
                f"{head}train {split.train[0]}..{split.train[1]} ({len(problem.train)})  "
                f"validation {split.validation[0]}..{split.validation[1]} "
                f"({len(problem.validation)})  test from {split.test[0]} ({len(problem.test)})"
            )
        else:
            print(
                f"{head}stratified split, seed {split.seed}: train {len(problem.train)}  "
                f"validation {len(problem.validation)}  test {len(problem.test)}"
            )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m prometheus.selection")
    sub = parser.add_subparsers(dest="stage", required=True)
    reg = sub.add_parser("registry")
    reg.add_argument("--backup", action="store_true")
    sub.add_parser("assign")
    sta = sub.add_parser("status")
    sta.add_argument("--workers", type=int, default=14)
    rou = sub.add_parser("route")
    rou.add_argument("task", choices=[t.id for t in tasks.TASKS])
    rou.add_argument("--problem")
    rou.add_argument("--allow-experimental", action="store_true")
    sub.add_parser("matrix")
    pan = sub.add_parser("panels")
    pan.add_argument("ids", nargs="*")
    pan.add_argument("--dry-run", action="store_true", help="check, do not write manifests")
    args = parser.parse_args(argv)
    if args.stage == "registry":
        return _registry(args.backup)
    if args.stage == "assign":
        return _assign()
    if args.stage == "status":
        return _status(args.workers)
    if args.stage == "route":
        return _route(args.task, args.problem, args.allow_experimental)
    if args.stage == "panels":
        return _panels(args.ids, not args.dry_run)
    return _matrix()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
