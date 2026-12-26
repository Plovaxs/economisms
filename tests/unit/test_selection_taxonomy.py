"""The model taxonomy, on a synthetic detail file and on the recorded one."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from prometheus.selection import router, tasks, taxonomy

RECORDED = router.MANIFEST.parent


def _entry(problem: str, track: str = "N") -> dict[str, Any]:
    return {
        "problem": problem,
        "track": track,
        "basic_rule": "persistence",
        "champion": "lstm",
        "challengers": [{"model": "lightgbm"}],
        "against_basic_rule": {
            "lstm": {"decision": "better"},
            "lightgbm": {"decision": "better"},
            "ar": {"decision": "worse"},
            "ridge": {"decision": "inconclusive"},
            "gru": {"decision": "equivalent"},
        },
    }


def _manifest() -> dict[str, Any]:
    return {"active": "2", "versions": {"2": {"detail": "results/assignment_v2.json"}}}


def test_role_reads_every_kind_of_cell() -> None:
    entry = _entry("n2_volatility")
    assert taxonomy.role(entry, "lstm") == "champion"
    assert taxonomy.role(entry, "lightgbm") == "challenger"
    assert taxonomy.role(entry, "persistence") == "basic"
    assert taxonomy.role(entry, "ar") == "worse"
    assert taxonomy.role(entry, "tft") is None


def test_grid_orders_families_and_marks_missing_problems() -> None:
    other = _entry("z_unknown") | {"against_basic_rule": {}, "challengers": []}
    table = taxonomy.grid([_entry("n2_volatility"), other])
    assert list(table) == ["basic", "econometric", "ml", "deep"]
    assert table["ml"]["ridge"] == {"n2_volatility": "inconclusive", "z_unknown": None}


def test_family_key_puts_unknown_families_last() -> None:
    assert taxonomy._family_key("quantum") < taxonomy._family_key("new_family")


def test_tasks_of_reads_the_registry() -> None:
    registry = (tasks.Task("a", "Task A", "s", ("p1",)), tasks.Task("b", "Task B", "s"))
    assert taxonomy.tasks_of("p1", registry) == ["Task A"]
    assert taxonomy.tasks_of("p2", registry) == []


def test_render_marks_cells_and_counts_families() -> None:
    text = taxonomy.render(_manifest(), [_entry("n2_volatility"), _entry("zz", "E")])
    assert "| zz | E | `persistence` | - |" in text
    assert "| `lstm` | **C** | **C** |" in text
    assert "| `ar` | − | − |" in text
    assert "| `gru` | = | = |" in text
    assert "| Deep learning | 2 | 2 | 0 | 0 | 0 |" in text
    assert "| Econometric | 1 | 0 | 0 | 0 | 2 |" in text


def test_main_writes_the_recorded_document(tmp_path: Path) -> None:
    manifest = router.load(RECORDED / "assignments.json")
    info = manifest["versions"][manifest["active"]]
    for name in ("assignments.json", info["detail"]):
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text((RECORDED / name).read_text(encoding="utf-8"), encoding="utf-8")
    assert taxonomy.main(tmp_path) == 0
    written = (tmp_path / "MODEL_TAXONOMY.md").read_text(encoding="utf-8")
    assert written == (RECORDED / "MODEL_TAXONOMY.md").read_text(encoding="utf-8")
    detail = json.loads((RECORDED / info["detail"]).read_text(encoding="utf-8"))["problems"]
    for entry in detail:
        assert f"| {entry['problem']} |" in written
