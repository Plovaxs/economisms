"""The thesis tables and figures that need a test result (docs/thesis/FIGURE_PLAN.md).

They are drawn from committed result files only: the assignments manifest with its per-version
detail files (T3) and the Track L report (L1-L9, and what the longer search changed on the test
period). Nothing here fits a model or reads data.

`python -m prometheus.selection.thesisresults` writes `docs/thesis/RESULTS_TABLES.md` and
`docs/thesis/figures/f12_track_l_hypotheses.png`.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from prometheus.arena.v2 import figures as arena_figures
from prometheus.selection import thesisfigures
from prometheus.selection.assign import family_of

ROOT = thesisfigures.ROOT
OUT = thesisfigures.OUT
FIGURES = thesisfigures.FIGURES
RESULTS_TABLES = OUT / "RESULTS_TABLES.md"
ASSIGNMENTS = ROOT / "docs" / "model_selection" / "assignments.json"
LARGE_RESULTS = ROOT / "docs" / "arena_v2" / "results" / "large_results.json"
DECISION_WORDS = {
    "better": "better",
    "worse": "worse",
    "equivalent": "equivalent (within the 2% band)",
    "inconclusive": "inconclusive (neither shown)",
}
table = thesisfigures.table


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def details(manifest: Mapping[str, Any], folder: Path) -> dict[str, dict[str, Any]]:
    """Each version's per-problem detail, keyed by version then problem."""
    found: dict[str, dict[str, Any]] = {}
    for version, entry in manifest["versions"].items():
        rows = _read(folder / entry["detail"])["problems"]
        found[version] = {row["problem"]: row for row in rows}
    return found


def _percent(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:+.1f}%"


def assignments_table(manifest: Mapping[str, Any], detail: Mapping[str, Any]) -> str:
    """T3: champion and status per problem in every version, and the newest against its rule."""
    versions = sorted(manifest["versions"], key=int)
    newest = versions[-1]
    header = ["Problem"]
    for version in versions:
        header += [f"v{version} champion", f"v{version} status"]
    header += [f"v{newest} against the basic rule", "Holm p", "Decision"]
    rows: list[list[Any]] = []
    for problem in sorted(manifest["versions"][newest]["assignments"]):
        row: list[Any] = [problem]
        for version in versions:
            entry = manifest["versions"][version]["assignments"].get(problem, {})
            row += [entry.get("champion", "-"), entry.get("status", "-")]
        last = detail[newest][problem]
        against = last.get("champion_against_basic")
        if against is None:
            row += [f"is the basic rule ({last['basic_rule']})", "-", "-"]
        else:
            row += [
                f"{_percent(against['relative_difference'])} vs {last['basic_rule']}",
                f"{against['holm_p_over_problems']:.3f}",
                against["decision"],
            ]
        rows.append(row)
    return table(header, rows) + (
        "\n\nA champion is named from validation losses alone; its status comes from the test "
        "comparison with the problem's basic rule after Holm's correction over the problems "
        "(protocol section 5). A negative difference means the champion is more accurate. "
        + str(manifest["versions"][newest]["note"])
    )


def hypotheses_table(hypotheses: Mapping[str, Mapping[str, Any]]) -> str:
    """L1-L9 with their written expectations."""
    rows = []
    for name, h in sorted(hypotheses.items(), key=lambda kv: int(kv[0][1:])):
        reference = h["difference"] / h["relative_difference"] if h["relative_difference"] else 0.0
        low = h["interval90_low"] / reference if reference else 0.0
        high = h["interval90_high"] / reference if reference else 0.0
        rows.append(
            [
                name,
                h["problem"],
                f"{h['model']} against {h['against']} ({h['roles']})",
                _percent(h["relative_difference"]),
                f"{_percent(low)} to {_percent(high)}",
                f"{h['p_holm']:.3f}",
                DECISION_WORDS.get(h["decision"], h["decision"]),
                h["written_expectation"],
            ]
        )
    header = [
        "",
        "Problem",
        "Comparison",
        "Relative difference",
        "90% interval",
        "Holm p",
        "Decision",
        "Written expectation",
    ]
    counts = {d: sum(h["decision"] == d for h in hypotheses.values()) for d in DECISION_WORDS}
    summary = ", ".join(f"{n} {d}" for d, n in counts.items() if n)
    return table(header, rows) + (
        f"\n\nOf the nine: {summary}. Block bootstrap of the monthly test losses, Holm's "
        "correction over the nine, a 2% band for equivalence; a negative difference means the "
        "first model is more accurate. Not significant is never read as equal."
    )


def search_effect_table(change: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> str:
    """What 300 draws changed on the test period against 30, per problem and family."""
    rows = []
    for problem in sorted(change):
        by_family: dict[str, list[Mapping[str, Any]]] = {}
        for model, entry in change[problem].items():
            by_family.setdefault(family_of(model), []).append(entry)
        for family in sorted(by_family):
            entries = by_family[family]
            moved = [e for e in entries if e["exceeds_seed_spread"]]
            ratios = [e["test_loss_300"] / e["test_loss_30"] - 1 for e in entries]
            rows.append(
                [
                    problem,
                    arena_figures.FAMILY_NAMES.get(family, family),
                    len(entries),
                    len(moved),
                    sum(e["test_loss_300"] < e["test_loss_30"] for e in moved),
                    sum(e["test_loss_300"] > e["test_loss_30"] for e in moved),
                    _percent(float(np.median(ratios))),
                ]
            )
    header = [
        "Problem",
        "Family",
        "Models",
        "Moved beyond seed spread",
        "of which better",
        "of which worse",
        "Median change in test loss",
    ]
    return table(header, rows) + (
        "\n\nTest loss of each model's selected setting after 300 search draws against the same "
        "model after 30 (track B). A change counts as moved only when it exceeds the spread over "
        "the five evaluation seeds. Descriptive: no test here decides anything."
    )


def hypotheses_figure(hypotheses: Mapping[str, Mapping[str, Any]], folder: Path = FIGURES) -> Path:
    """F12: L1-L9 as relative differences with 90% intervals and the 2% equivalence band."""
    arena_figures._style()
    names = sorted(hypotheses, key=lambda n: int(n[1:]))
    figure, axes = plt.subplots(figsize=(8.2, 0.48 * len(names) + 1.6))
    axes.axvspan(-2.0, 2.0, color=arena_figures.GRID, alpha=0.6, linewidth=0)
    axes.axvline(0.0, color=arena_figures.MUTED, linewidth=1.0)
    for position, name in enumerate(names):
        h = hypotheses[name]
        reference = h["difference"] / h["relative_difference"] if h["relative_difference"] else 1.0
        centre = 100 * h["relative_difference"]
        low = 100 * h["interval90_low"] / reference
        high = 100 * h["interval90_high"] / reference
        family = "hybrid" if "K300" in h["roles"] else "deep"
        colour = arena_figures.COLOURS[family]
        axes.plot([low, high], [position, position], color=colour, linewidth=2.0)
        axes.plot(
            centre,
            position,
            marker="o",
            markersize=8,
            color=colour,
            markeredgecolor=arena_figures.SURFACE,
            markeredgewidth=1.5,
        )
        axes.annotate(
            h["decision"],
            xy=(1.0, position),
            xycoords=("axes fraction", "data"),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=arena_figures.INK2,
        )
    labels = [
        f"{n} · {thesisfigures.PROBLEM_TITLES.get(hypotheses[n]['problem'], '')} · "
        f"{hypotheses[n]['roles'].replace(' against ', ' vs ')}"
        for n in names
    ]
    axes.set_yticks(range(len(names)), labels, fontsize=8)
    axes.invert_yaxis()
    axes.grid(axis="x")
    axes.set_xlabel("Relative difference in test loss, % (negative: first model more accurate)")
    handles = [
        Line2D([], [], color=arena_figures.COLOURS["deep"], marker="o", label="deep vs classical"),
        Line2D(
            [],
            [],
            color=arena_figures.COLOURS["hybrid"],
            marker="o",
            label="circuit vs its classical twin",
        ),
        Rectangle((0, 0), 1, 1, color=arena_figures.GRID, label="±2% equivalence band"),
    ]
    axes.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.2), ncols=3, fontsize=8
    )
    axes.set_title(
        "Track L: L1-L9 with 90% intervals (Holm over the nine)",
        loc="left",
        fontsize=11,
        fontweight="bold",
    )
    return thesisfigures._save(figure, "f12_track_l_hypotheses", folder)


def results_document(
    manifest: Mapping[str, Any], detail: Mapping[str, Any], large: Mapping[str, Any]
) -> str:
    return (
        "\n\n".join(
            [
                "# Thesis tables that need a test result (generated)",
                "Written by `python -m prometheus.selection.thesisresults` from "
                "`docs/model_selection/assignments.json` with its detail files and "
                "`docs/arena_v2/results/large_results.json`. Do not edit by hand. The tables that "
                "need no test result are in `TABLES.md`; the plan of all figures and tables is "
                "`FIGURE_PLAN.md`.",
                "## T3. Champion per problem, by version of the assignments",
                assignments_table(manifest, detail),
                "## T6. Track L hypotheses (figure F12)",
                hypotheses_table(large["hypotheses"]),
                "## T7. Track L: what the longer search changed on the test period",
                search_effect_table(large["change_from_track_b"]),
            ]
        )
        + "\n"
    )


def main(
    figures_dir: Path = FIGURES,
    out: Path = RESULTS_TABLES,
    assignments: Path = ASSIGNMENTS,
    large_results: Path = LARGE_RESULTS,
) -> int:
    manifest = _read(assignments)
    detail = details(manifest, assignments.parent)
    large = _read(large_results)
    figure = hypotheses_figure(large["hypotheses"], figures_dir)
    out.write_text(results_document(manifest, detail, large), "utf-8")
    for path in (figure, out):
        print(f"wrote {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
