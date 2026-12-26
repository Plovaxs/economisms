"""What the model selection says, for the desktop window: the router's answers and the monitor.

The window asks; it never substitutes. A lab that measures a task (INFLATIONCAST, RECESSIONNET,
Q-MACRO) shows the router's answer for that task beside its own candidates, and the Arena v2 page
shows the answer for every task and the progress of the search plan. Nothing here imports the
numerical libraries: the router reads the assignment manifest, the monitor reads the search's own
files, and the paths below are checked against `prometheus.arena.v2.large` by the tests (importing
that module would import torch into the window).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from prometheus.selection import monitor, router, tasks

ROOT = Path(__file__).resolve().parents[3]
MANIFEST = router.MANIFEST
PLAN = ROOT / "docs" / "arena_v2" / "manifests" / "large_plan.json"
SELECTION_DIRS = {
    0: PLAN.parent / "selection_large",
    1: PLAN.parent / "selection_large",
    2: PLAN.parent / "selection_large",
    3: PLAN.parent / "selection_large_3000",
}
JOURNALS = ROOT / "arena_v2_work" / "search_large"
KIND_TASKS = {
    "inflationcast": "inflation",
    "recessionnet_kaggle": "recession",
    "qmacro": "stock_market",
}
"""The labs that measure a task of the registry, and which task."""


def _manifest(path: Path) -> dict[str, Any] | None:
    try:
        return router.load(path)
    except (OSError, ValueError):
        return None


def describe(answer: router.Route) -> str:
    """One plain sentence for a router answer."""
    where = f" on {answer.problem}" if answer.problem else ""
    version = f" (assignments version {answer.version})" if answer.version else ""
    if answer.model is not None:
        return (
            f"Model selection{version}: {answer.model} ({answer.family}, {answer.status}){where}. "
            "Research evidence only, not approved for use."
        )
    if answer.status == "basic_rule_only":
        rule = answer.evidence.get("basic_rule", "the basic rule")
        return (
            f"Model selection{version}: no model was shown to beat the basic rule {rule}{where}, "
            "so the evidence points to the basic rule."
        )
    return f"Model selection{version}: insufficient evidence{where} ({answer.reason})."


def advice(kind: str, path: Path = MANIFEST) -> str | None:
    """The router's answer for the task a lab measures, or None when the lab measures none."""
    task = KIND_TASKS.get(kind)
    if task is None:
        return None
    manifest = _manifest(path)
    if manifest is None:
        return "Model selection: no assignment manifest in this installation."
    return describe(router.route(task, manifest=manifest))


def routes_markdown(path: Path = MANIFEST) -> str:
    """The router's answer for every task of the registry, as a Markdown table."""
    manifest = _manifest(path)
    if manifest is None:
        return "## Model selection\n\nNo assignment manifest in this installation."
    lines = [
        "## Model selection",
        "",
        f"What `prometheus.selection.router` answers for each task, from version "
        f"{manifest['active']} of the assignments. Exploratory problems are not used unless asked "
        "for; no assignment is approved. The full tables are `docs/model_selection/"
        "ASSIGNMENT_MATRIX.md` and `MODEL_TAXONOMY.md`.",
        "",
        "| Task | Answer | Problem | Model | Why |",
        "|---|---|---|---|---|",
    ]
    for task in tasks.TASKS:
        for problem in task.problems or (None,):
            answer = router.route(task.id, problem=problem, manifest=manifest)
            model = answer.model or answer.evidence.get("basic_rule", "-")
            why = answer.reason.replace("|", "/")
            row = [task.name, f"`{answer.status}`", problem or "-", f"`{model}`", why]
            lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def monitor_markdown(
    plan_path: Path = PLAN,
    selection_dirs: dict[int, Path] | None = None,
    journals: Path = JOURNALS,
    workers: int = 14,
) -> str:
    """The progress of the Track L search plan, read from its files."""
    if not plan_path.is_file():
        return "## Search monitor\n\nNo search plan in this installation."
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    state = monitor.status(plan, selection_dirs or SELECTION_DIRS, journals, workers=workers)
    resources = state["resources"]
    readings = [
        f"{label}: {resources[key]}{unit}"
        for key, label, unit in (
            ("load_average_1m", "load average", ""),
            ("memory_available_gb", "memory available", " GB"),
            ("disk_free_gb", "disk free", " GB"),
            ("highest_thermal_zone_c", "hottest sensor", " °C"),
        )
        if key in resources
    ]
    lines = [
        "## Search monitor (Track L plan)",
        "",
        "Read from the plan, the selection files and the trial journals; it never signals or "
        "changes a search.",
        "",
        "| Jobs | Finished | Running | Stale | Pending | Work done | Trials recorded | "
        "Remaining (estimate) |",
        "|---|---|---|---|---|---|---|---|",
        f"| {state['jobs']} | {state['finished']} | {state['running']} | {state['stale']} | "
        f"{state['pending']} | {100 * state['work_done_share']:.1f}% | "
        f"{state['trials_recorded']:,} | {state['estimate']['remaining_hours']} h |",
        "",
        "This machine now: " + ("; ".join(readings) if readings else "no readings offered") + ".",
    ]
    if state["running_jobs"]:
        lines += ["", "| Running job | State |", "|---|---|"]
        lines += [f"| {j['problem']} {j['model']} | {j['state']} |" for j in state["running_jobs"]]
    return "\n".join(lines)
