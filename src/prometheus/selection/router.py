"""Which model for this task? Read from the versioned assignment manifest (protocol section 6).

The router never substitutes a model. It answers with the active version's assignment for the
task (and panel, if the task has several), or with `insufficient_evidence` and the reason. A
challenger is returned only when the caller names it and it is listed for that assignment.
Promotion and rollback switch the active version and append to the history; nothing is deleted.
This module does not import the numerical libraries.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from prometheus.selection import tasks

MANIFEST = Path(__file__).resolve().parents[3] / "docs" / "model_selection" / "assignments.json"
USABLE = ("provisional", "experimental")


@dataclass(frozen=True)
class Route:
    task: str
    status: str
    problem: str | None = None
    model: str | None = None
    family: str | None = None
    version: str | None = None
    reason: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)

    @property
    def available(self) -> bool:
        return self.model is not None


def _write(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def load(path: Path = MANIFEST) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(
            f"{path}: no assignment manifest; run `python -m prometheus.selection assign`"
        )
    manifest: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("active") not in manifest.get("versions", {}):
        raise ValueError(f"{path}: the active version is not in the manifest")
    return manifest


def route(
    task_id: str,
    *,
    problem: str | None = None,
    challenger: str | None = None,
    allow_experimental: bool = False,
    manifest: dict[str, Any] | None = None,
) -> Route:
    """The model to use for a task, or an explicit answer that there is none."""
    task = tasks.by_id(task_id)
    if not task.problems:
        return Route(task_id, "insufficient_evidence", reason=f"{task.status}: {task.note}")
    chosen = problem or task.problems[0]
    if chosen not in task.problems:
        raise ValueError(f"{chosen!r} does not measure {task_id!r}; choose from {task.problems}")
    book = manifest if manifest is not None else load()
    version = book["active"]
    entry = book["versions"][version]["assignments"].get(chosen)
    if entry is None:
        return Route(
            task_id, "insufficient_evidence", chosen, version=version, reason="not assigned"
        )
    status = entry["status"]
    evidence = {"version": version, "detail": book["versions"][version]["detail"]}
    if status == "experimental" and not allow_experimental:
        return Route(
            task_id,
            "insufficient_evidence",
            chosen,
            version=version,
            reason="exploratory problem only; pass allow_experimental to use it",
            evidence=evidence,
        )
    if status not in USABLE:
        return Route(
            task_id,
            status,
            chosen,
            version=version,
            reason=f"no model was shown to beat the basic rule {entry['basic_rule']!r}",
            evidence=evidence | {"basic_rule": entry["basic_rule"]},
        )
    model = entry["champion"]
    if challenger is not None:
        if challenger not in entry["challengers"]:
            raise ValueError(f"{challenger!r} is not a listed challenger for {chosen}")
        model = challenger
    return Route(
        task_id,
        status,
        chosen,
        model=model,
        family=entry["champion_family"] if model == entry["champion"] else None,
        version=version,
        reason="champion" if model == entry["champion"] else "listed challenger, asked for by name",
        evidence=evidence,
    )


def promote(version: str, path: Path = MANIFEST) -> dict[str, Any]:
    """Make an existing version active; recorded in the history."""
    manifest = load(path)
    if version not in manifest["versions"]:
        raise KeyError(f"no version {version!r}")
    manifest["history"].append(
        {"action": "promote", "version": version, "previous": manifest["active"]}
    )
    manifest["active"] = version
    _write(path, manifest)
    return manifest


def rollback(path: Path = MANIFEST) -> dict[str, Any]:
    """Go back to the version that was active before the current one."""
    manifest = load(path)
    previous = next(
        (
            h["previous"]
            for h in reversed(manifest["history"])
            if h["version"] == manifest["active"]
        ),
        None,
    )
    if previous is None:
        raise ValueError("nothing to roll back to")
    manifest["history"].append(
        {"action": "rollback", "version": previous, "previous": manifest["active"]}
    )
    manifest["active"] = previous
    _write(path, manifest)
    return manifest
