"""The thesis figures and tables that need no test result (docs/thesis/FIGURE_PLAN.md).

They are drawn from the panel manifests, the Track T plan and the Track L selection files, which
hold validation losses only. Figures that need a test result (F5-F11, T3's second version, T4) are
drawn by other code after their analyses run.

`python -m prometheus.selection.thesisfigures` writes `docs/thesis/figures/` and
`docs/thesis/TABLES.md`.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import NullLocator

from prometheus.arena.v2 import figures as arena_figures
from prometheus.arena.v2 import large
from prometheus.selection import trackt
from prometheus.selection.panels import core

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "docs" / "thesis"
FIGURES = OUT / "figures"
TABLES = OUT / "TABLES.md"
SELECTION_300 = large.MANIFESTS / "selection_large"
SELECTION_3000 = large.MANIFESTS / "selection_large_3000"
INK, INK2 = arena_figures.INK, arena_figures.INK2
MUTED, GRID = arena_figures.MUTED, arena_figures.GRID
PART_COLOURS = {"train": "#2a78d6", "validation": "#eda100", "test": "#898781"}
PROBLEM_TITLES = {
    "n1_inflation": "N1 · Inflation",
    "n2_volatility": "N2 · Realised volatility",
    "n3_return": "N3 · Excess return",
}


# --- reading ------------------------------------------------------------------------------------


def manifests(folder: Path | None = None) -> list[dict[str, Any]]:
    folder = core.PANEL_MANIFESTS if folder is None else folder
    return [json.loads(p.read_text("utf-8")) for p in sorted(folder.glob("*.json"))]


def selections(
    folder_300: Path = SELECTION_300, folder_3000: Path = SELECTION_3000
) -> dict[str, dict[str, Any]]:
    """problem__model -> the longest Track L search of that model (3,000 draws where it exists)."""
    out: dict[str, dict[str, Any]] = {}
    for folder in (folder_300, folder_3000):  # the 3,000-draw file replaces the 300-draw one
        for path in sorted(folder.glob("*.json")):
            out[path.stem] = json.loads(path.read_text("utf-8"))
    return out


def year(text: str) -> float:
    """'1917', '1917-03' or '1917-03-15' as a fractional year (start of the period)."""
    parts = [int(p) for p in text.split("-")]
    value = float(parts[0])
    if len(parts) > 1:
        value += (parts[1] - 1) / 12
    if len(parts) > 2:
        value += (parts[2] - 1) / 365.25
    return value


# --- figures ------------------------------------------------------------------------------------


def _save(figure: Figure, name: str, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.png"
    figure.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return path


def evidence_layers(folder: Path = FIGURES) -> Path:
    """F1: the three evidence layers and the confirmatory protocol, each with its protocol."""
    arena_figures._style()
    figure, axes = plt.subplots(figsize=(9.5, 4.2))
    axes.set_axis_off()
    axes.set_xlim(0, 10)
    axes.set_ylim(0, 5)
    boxes = [
        (
            0.2,
            3.0,
            "Second model arena",
            "7 problems, every family,\nsame splits and budget",
            "docs/arena_v2/PROTOCOL.md",
        ),
        (
            3.5,
            3.0,
            "Track L",
            "same problems, 300 draws\n(3,000 for classical ML)",
            "PROTOCOL.md section 9",
        ),
        (6.8, 3.0, "Track T", "19 new tasks, panels\nfrom public data", "PROTOCOL_PANELS.md"),
        (6.8, 0.4, "Atlas", "which design wins where;\ncrises and tails", "PROTOCOL_ATLAS.md"),
        (
            0.2,
            0.4,
            "Confirmatory protocol",
            "frozen 2026-11-26, data read\nonly after the freeze",
            "DOI 10.5281/zenodo.24557019",
        ),
    ]
    for x, y, title, body, source in boxes:
        axes.add_patch(
            FancyBboxPatch(
                (x, y),
                3.0,
                1.6,
                boxstyle="round,pad=0.02,rounding_size=0.12",
                facecolor="white",
                edgecolor=INK2,
                linewidth=1.0,
            )
        )
        axes.text(
            x + 1.5,
            y + 1.25,
            title,
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
            color=INK,
        )
        axes.text(x + 1.5, y + 0.72, body, ha="center", va="center", fontsize=8, color=INK2)
        axes.text(x + 1.5, y + 0.2, source, ha="center", va="center", fontsize=7, color=MUTED)
    arrow = {"arrowstyle": "-|>", "color": INK2, "linewidth": 1.0}
    axes.annotate("", xy=(3.5, 3.8), xytext=(3.2, 3.8), arrowprops=arrow)
    axes.annotate("", xy=(6.8, 3.8), xytext=(6.5, 3.8), arrowprops=arrow)
    axes.annotate("", xy=(8.3, 2.0), xytext=(8.3, 3.0), arrowprops=arrow)
    axes.text(3.35, 4.75, "assignments v1", ha="center", fontsize=7, color=MUTED)
    axes.text(6.65, 4.75, "assignments v2", ha="center", fontsize=7, color=MUTED)
    axes.text(
        5.0,
        1.2,
        "Only the confirmatory protocol tests claims;\nthe other four layers are "
        "exploratory and labelled so",
        ha="center",
        va="center",
        fontsize=7,
        color=MUTED,
    )
    axes.set_title(
        "Evidence layers of the thesis, each with a protocol written before its results", loc="left"
    )
    return _save(figure, "f1_evidence_layers", folder)


def splits(entries: Sequence[Mapping[str, Any]], folder: Path = FIGURES) -> Path:
    """F3: every time-ordered panel's train, validation and test parts on one time axis."""
    arena_figures._style()
    timed = [e for e in entries if isinstance(e.get("split"), Mapping) and "train" in e["split"]]
    untimed = [e["panel"] for e in entries if e not in timed]
    figure, axes = plt.subplots(figsize=(9.5, 0.36 * len(timed) + 1.4))
    for row, entry in enumerate(reversed(timed)):
        split = entry["split"]
        for part in ("train", "validation", "test"):
            start, end = (year(t) for t in split[part])
            axes.barh(
                row,
                end - start,
                left=start,
                height=0.62,
                color=PART_COLOURS[part],
                edgecolor="white",
                linewidth=1.0,
            )
    axes.set_yticks(range(len(timed)), [e["panel"] for e in reversed(timed)])
    axes.set_xlabel("Target date")
    axes.grid(axis="x")
    axes.set_axisbelow(True)
    handles = [Line2D([0], [0], color=c, linewidth=6, label=p) for p, c in PART_COLOURS.items()]
    axes.legend(handles=handles, loc="lower left", ncols=3, bbox_to_anchor=(0, 1.0))
    if untimed:
        axes.text(
            1.0,
            -0.12 - 0.1 / max(1, len(timed) / 10),
            "Not on a time axis: "
            + ", ".join(untimed)
            + " (random stratified split, or a decision layer on N3's "
            "split)",
            transform=axes.transAxes,
            ha="right",
            va="top",
            fontsize=7,
            color=MUTED,
        )
    axes.set_title("Track T panels: train, validation and test by target date", loc="left", pad=26)
    return _save(figure, "f3_splits", folder)


def curve_points(entry: Mapping[str, Any]) -> list[tuple[int, float]]:
    return [(int(c["draws"]), float(c["validation_loss"])) for c in entry["curve"]]


def search_curves(chosen: Mapping[str, Mapping[str, Any]], folder: Path = FIGURES) -> Path:
    """F4: the selected setting's validation loss against search draws, relative to 30 draws."""
    arena_figures._style()
    problems = sorted({e["problem"] for e in chosen.values()})
    figure, panels = plt.subplots(
        1, len(problems), figsize=(4.0 * len(problems), 3.8), sharey=True, squeeze=False
    )
    for axes, problem in zip(panels[0], problems, strict=True):
        by_family: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
        for entry in (e for e in chosen.values() if e["problem"] == problem):
            points = curve_points(entry)
            first = points[0][1]
            draws = [d for d, _ in points]
            ratio = [v / first for _, v in points]
            colour = arena_figures.COLOURS[entry["family"]]
            axes.plot(draws, ratio, color=colour, alpha=0.25, linewidth=0.8)
            for d, r in zip(draws, ratio, strict=True):
                by_family[entry["family"]][d].append(r)
        for family, points_by_draw in sorted(by_family.items()):
            draws = sorted(points_by_draw)
            axes.plot(
                draws,
                [float(np.median(points_by_draw[d])) for d in draws],
                marker="o",
                markersize=4,
                color=arena_figures.COLOURS[family],
                linewidth=2.0,
            )
        axes.set_xscale("log")
        axes.set_xticks([30, 100, 300, 1000, 3000], ["30", "100", "300", "1k", "3k"])
        axes.xaxis.set_minor_locator(NullLocator())
        axes.axhline(1.0, color=GRID, linewidth=1.0)
        axes.grid(axis="y")
        axes.set_title(PROBLEM_TITLES.get(problem, problem), loc="left")
        axes.set_xlabel("Search draws")
    panels[0][0].set_ylabel("Validation loss of the selected setting\nrelative to 30 draws")
    families = sorted({e["family"] for e in chosen.values()})
    handles = [
        Line2D(
            [0],
            [0],
            color=arena_figures.COLOURS[f],
            linewidth=2,
            label=arena_figures.FAMILY_NAMES[f],
        )
        for f in families
    ]
    figure.legend(
        handles=handles, loc="lower center", ncols=len(handles), bbox_to_anchor=(0.5, -0.08)
    )
    figure.suptitle(
        "Track L: what longer searches bought on validation (thin: one model; "
        "thick: family median)",
        x=0.01,
        y=1.04,
        ha="left",
        fontsize=11,
        fontweight="bold",
    )
    return _save(figure, "f4_search_curves", folder)


# --- tables -------------------------------------------------------------------------------------


def _cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(_cell(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def panels_table(entries: Sequence[Mapping[str, Any]]) -> str:
    """T1: panels, target, frequency, series, channels, samples per part, sources."""
    rows = []
    for e in entries:
        samples = e.get("samples", {})
        rows.append(
            [
                e["panel"],
                e.get("title") or "Allocation: a decision layer over the N2 and N3 forecasts",
                e.get("frequency") or "-",
                len(e.get("series", [])) or "-",
                len(e.get("channels", [])) or "-",
                samples.get("train", "-"),
                samples.get("validation", "-"),
                samples.get("test", "-"),
                ", ".join(sorted(e.get("sources", {}))) or "-",
            ]
        )
    return table(
        [
            "Panel",
            "Target",
            "Freq.",
            "Series",
            "Channels",
            "Train",
            "Validation",
            "Test",
            "Source files",
        ],
        rows,
    )


def timing_table(entries: Sequence[Mapping[str, Any]]) -> str:
    """The source of F2: when each panel's information is known."""
    rows = [
        [e["panel"], "; ".join(t.rstrip(". ") for t in e["timing"])]
        for e in entries
        if e.get("timing")
    ]
    return table(["Panel", "Timing of information"], rows)


def models_table(made: Mapping[str, Any]) -> str:
    """T2: how many models each panel's Track T plan fits, by kind."""
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for job in made["jobs"]:
        counts[job["panel"]][job["kind"]] += 1
    kinds = [k for k in trackt.ORDER if any(k in c for c in counts.values())]
    rows = [
        [panel, *(counts[panel].get(k, 0) or "" for k in kinds), sum(counts[panel].values())]
        for panel in sorted(counts)
    ]
    rows.append(
        ["all", *(sum(c.get(k, 0) for c in counts.values()) for k in kinds), len(made["jobs"])]
    )
    left_out = "; ".join(f"{k}: {v}" for k, v in made["left_out"].items())
    return table(["Panel", *kinds, "Jobs"], rows) + f"\n\nLeft out of the plan: {left_out}."


def compute_table(chosen: Mapping[str, Mapping[str, Any]]) -> str:
    """T5 (Track L part): recorded trial time of the longest search per model, by family."""
    hours: dict[str, float] = defaultdict(float)
    trials: dict[str, int] = defaultdict(int)
    for entry in chosen.values():
        hours[entry["family"]] += sum(entry["trial_seconds"]) / 3600
        trials[entry["family"]] += len(entry["trial_seconds"])
    rows = [[arena_figures.FAMILY_NAMES[f], trials[f], f"{hours[f]:,.0f}"] for f in sorted(hours)]
    rows.append(["all", sum(trials.values()), f"{sum(hours.values()):,.0f}"])
    return table(["Family", "Trials", "Processor-hours"], rows) + (
        "\n\nEach trial ran on one processor thread. The trials replayed from track B are "
        "counted with their recorded times. Track T and the Track L evaluation are added when "
        "they have run."
    )


def tables_document(
    entries: Sequence[Mapping[str, Any]],
    made: Mapping[str, Any],
    chosen: Mapping[str, Mapping[str, Any]],
) -> str:
    return (
        "\n\n".join(
            [
                "# Thesis tables that need no test result (generated)",
                "Written by `python -m prometheus.selection.thesisfigures` from the panel "
                "manifests, the Track T plan and the Track L selection files (validation losses "
                "only). Do not edit by hand. Figures are in `docs/thesis/figures/`; the plan of "
                "all figures and tables is `FIGURE_PLAN.md`.",
                "## T1. Panels",
                panels_table(entries),
                "## F2 (source). Timing of information",
                timing_table(entries),
                "## T2. Models fitted per panel in Track T",
                models_table(made),
                "## T5 (Track L search). Compute by family",
                compute_table(chosen),
            ]
        )
        + "\n"
    )


def main(
    figures_dir: Path = FIGURES, tables: Path = TABLES, manifests_dir: Path | None = None
) -> int:
    entries = manifests(manifests_dir)
    chosen = selections()
    made = trackt.plan(manifests_dir)
    for path in (
        evidence_layers(figures_dir),
        splits(entries, figures_dir),
        search_curves(chosen, figures_dir),
    ):
        print(f"wrote {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")
    tables.write_text(tables_document(entries, made, chosen), "utf-8")
    print(f"wrote {tables.relative_to(ROOT) if tables.is_relative_to(ROOT) else tables}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
