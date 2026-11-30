"""Every GitHub Actions workflow in this repository is valid YAML with the shape Actions needs.

Why this exists: `ci.yml` once held an unquoted `--only-binary=:all:` (a colon followed by a
space inside a plain scalar is a YAML mapping key), GitHub refused the whole file, and every push
for about three weeks scheduled zero jobs without a single local check noticing.
`test_supply_chain_posture.py` scans the workflows line by line, which cannot see a syntax error.
This test parses them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = sorted((ROOT / ".github" / "workflows").glob("*.yml"))


def load(path: Path) -> dict[Any, Any]:
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict), f"{path.name} is not a mapping"
    return loaded


def test_the_workflows_are_found() -> None:
    assert len(WORKFLOWS) >= 8


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_a_workflow_parses_and_has_jobs_with_steps(path: Path) -> None:
    workflow = load(path)
    # YAML 1.1 reads the key `on` as the boolean True; GitHub accepts either spelling
    assert "on" in workflow or True in workflow, f"{path.name} has no trigger"
    jobs = workflow.get("jobs")
    assert isinstance(jobs, dict) and jobs, f"{path.name} has no jobs"
    for name, job in jobs.items():
        assert isinstance(job, dict), f"{path.name}: job {name} is not a mapping"
        if "uses" in job:  # a reusable workflow has no steps
            continue
        assert "runs-on" in job, f"{path.name}: job {name} has no runs-on"
        steps = job.get("steps")
        assert isinstance(steps, list) and steps, f"{path.name}: job {name} has no steps"
        for step in steps:
            assert isinstance(step, dict), (
                f"{path.name}: job {name} has a step that is not a mapping"
            )
            assert "run" in step or "uses" in step, (
                f"{path.name}: job {name} step {step.get('name')!r} does nothing"
            )


def test_the_original_failure_is_a_parse_error() -> None:
    """The exact shape that broke ci.yml is an error here, so this test would have caught it."""
    broken = "steps:\n  - run: python -m pip install --only-binary=:all: -r requirements.txt\n"
    with pytest.raises(yaml.YAMLError):
        yaml.safe_load(broken)
    quoted = "steps:\n  - run: python -m pip install --only-binary=':all:' -r requirements.txt\n"
    assert yaml.safe_load(quoted)["steps"][0]["run"].endswith("requirements.txt")


def test_the_screen_reader_audit_step_runs_on_a_push_and_a_schedule_not_only_on_a_dispatch() -> (
    None
):
    """`inputs` is empty on a push or a schedule, and in an Actions expression an empty string is
    equal to `false`: the condition `inputs.app != false` skipped the audit of the app on exactly
    the runs that exist to run it, and the run still showed green. The condition must say which
    event it is about."""
    workflow = load(ROOT / ".github" / "workflows" / "screen-reader.yml")
    steps = workflow["jobs"]["orca"]["steps"]
    audit = next(s for s in steps if s.get("name") == "What Orca says for the app")
    condition = str(audit["if"])
    assert "inputs.app != false" not in condition
    assert "github.event_name != 'workflow_dispatch'" in condition
    assert "inputs.app" in condition  # a dispatch can still ask for the self-test alone
