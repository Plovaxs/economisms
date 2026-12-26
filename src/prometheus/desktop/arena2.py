"""The second model arena, read from its committed files for the desktop window.

Like the findings page, the window keeps no copy. Every section is built from a file in
`docs/arena_v2/`:

- the champions of the primary study (`manifests/champions.json`) and of Track L
  (`manifests/champions_large.json`), both named from validation losses before any test prediction;
- the Track L hypotheses L1 to L9 (`results/large_results.json`), or a plain statement that they
  have not been reported yet;
- what the model selection's router answers for every task, the model taxonomy and the search
  monitor (`prometheus.desktop.selection`, reading `docs/model_selection/` and the search's files);
- the arena's own documents, as the Markdown they were written in;
- the figures in `docs/arena_v2/figures/`.

The files ship with a checkout, not with the installed package; when they are absent the page says
so rather than showing anything invented.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from prometheus.desktop import selection

ROOT = Path(__file__).resolve().parents[3] / "docs" / "arena_v2"
DOCUMENTS = (
    ("RESULTS_AND_LIMITATIONS.md", "Results and limitations"),
    ("METHODOLOGY.md", "Methodology"),
    ("STATISTICAL_ANALYSIS.md", "Statistical analysis"),
    ("HYPERPARAMETER_SEARCH.md", "Hyperparameter search"),
    ("MODEL_ARCHITECTURES.md", "Model architectures"),
    ("COMPUTATIONAL_COST.md", "Computational cost"),
    ("PROTOCOL.md", "Protocol"),
)
MARGIN = 0.02
"""The equivalence band of the arena's statistics (`statistics.MARGIN`), as a share of the loss."""
ROLES = {
    "C": "best classical (econometric or machine learning)",
    "D": "best deep network",
    "H": "best hybrid",
    "K": "that hybrid with its circuit replaced by a classical layer",
}
DECISION_WORDS = {
    "better": "better",
    "worse": "worse",
    "equivalent": "equivalent (within the 2% band)",
    "inconclusive": "inconclusive (neither shown)",
}


@dataclass(frozen=True, slots=True)
class Section:
    key: str
    label: str
    kind: str
    """"markdown" or "figure"."""
    markdown: str = ""
    path: Path | None = None


@dataclass(frozen=True, slots=True)
class Arena2:
    available: bool
    sections: tuple[Section, ...]
    track_l_reported: bool

    def get(self, key: str) -> Section:
        for section in self.sections:
            if section.key == key:
                return section
        raise KeyError(key)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None


def _cell(value: object) -> str:
    return str(value).replace("|", "\\|")


def champions_markdown(primary: Any, large: Any) -> str:
    lines = [
        "## Champions",
        "",
        "Each was named from validation losses and committed before any of its test predictions.",
        "",
        "### Primary study (30 search draws per model)",
        "",
    ]
    if isinstance(primary, dict) and primary:
        lines += ["| Problem | C | D | H | K |", "|---|---|---|---|---|"]
        for problem in sorted(primary):
            chosen = primary[problem]
            lines.append(
                f"| {_cell(problem)} | "
                + " | ".join(_cell(chosen.get(r, "—")) for r in ("C", "D", "H", "K"))
                + " |"
            )
    else:
        lines.append("Not found in this checkout.")
    lines += ["", "### Track L (300 draws; 3,000 for classical machine learning)", ""]
    panels = large.get("panels") if isinstance(large, dict) else None
    if isinstance(panels, dict) and panels:
        lines += [
            "| Problem | C300 | C3000 | D300 | H300 | K300 |",
            "|---|---|---|---|---|---|",
        ]
        for problem in sorted(panels):
            chosen = panels[problem]
            lines.append(
                f"| {_cell(problem)} | "
                + " | ".join(
                    _cell(chosen.get(r, "—")) for r in ("C300", "C3000", "D300", "H300", "K300")
                )
                + " |"
            )
    else:
        lines.append("Track L champions have not been committed yet.")
    lines += ["", "Roles: " + "; ".join(f"**{k}** {v}" for k, v in ROLES.items()) + "."]
    return "\n".join(lines)


def track_l_markdown(results: Any) -> tuple[str, bool]:
    hypotheses = results.get("hypotheses") if isinstance(results, dict) else None
    if not isinstance(hypotheses, dict) or not hypotheses:
        return (
            "## Track L hypotheses (L1 to L9)\n\n"
            "Not reported yet. The evaluation runs on the test months only after the champions "
            "above were committed; its report (`results/large_results.json`) appears here once "
            "it is written. Nothing is shown in its place.",
            False,
        )
    lines = [
        "## Track L hypotheses (L1 to L9)",
        "",
        "Holm's correction over the nine; block bootstrap of monthly test losses; a 2% band for "
        "equivalence. A negative difference means the first model is more accurate.",
        "",
        "| | Problem | Comparison | Relative difference | 90% interval | Holm p | Decision |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in sorted(hypotheses, key=lambda n: int(n[1:]) if n[1:].isdigit() else 99):
        h = hypotheses[name]
        # the margin is 2% of the reference loss, so the reference is margin / MARGIN
        margin = h.get("margin")
        if margin:
            reference = margin / MARGIN
            interval = (
                f"{h['interval90_low'] / reference:+.1%} to {h['interval90_high'] / reference:+.1%}"
            )
        else:
            interval = "—"
        lines.append(
            f"| {_cell(name)} | {_cell(h.get('problem', '—'))} | "
            f"{_cell(h.get('model', '?'))} against {_cell(h.get('against', '?'))} "
            f"({_cell(h.get('roles', ''))}) | {h.get('relative_difference', float('nan')):+.1%} | "
            f"{interval} | {h.get('p_holm', float('nan')):.3f} | "
            f"{_cell(DECISION_WORDS.get(str(h.get('decision')), h.get('decision')))} |"
        )
    lines += [
        "",
        "Written expectations, as the protocol fixed them before the results:",
        "",
        *(
            f"- **{name}**: {_cell(hypotheses[name].get('written_expectation', '—'))}"
            for name in sorted(hypotheses, key=lambda n: int(n[1:]) if n[1:].isdigit() else 99)
        ),
    ]
    return "\n".join(lines), True


def selection_sections(root: Path) -> list[Section]:
    """The router's answers, the model taxonomy and the search monitor, beside the arena."""
    chosen = root.parent / "model_selection"
    manifests = root / "manifests"
    found = [
        Section(
            "selection",
            "Model selection",
            "markdown",
            selection.routes_markdown(chosen / "assignments.json"),
        )
    ]
    try:
        taxonomy = (chosen / "MODEL_TAXONOMY.md").read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        taxonomy = ""
    if taxonomy:
        found.append(Section("doc:MODEL_TAXONOMY.md", "Model taxonomy", "markdown", taxonomy))
    dirs = {stage: manifests / "selection_large" for stage in (0, 1, 2)}
    dirs[3] = manifests / "selection_large_3000"
    monitor = selection.monitor_markdown(
        manifests / "large_plan.json", dirs, root.parent.parent / "arena_v2_work" / "search_large"
    )
    found.append(Section("monitor", "Search monitor", "markdown", monitor))
    return found


def load(root: Path = ROOT) -> Arena2:
    if not root.is_dir():
        return Arena2(False, (), False)
    sections = [
        Section(
            "champions",
            "Champions",
            "markdown",
            champions_markdown(
                _read_json(root / "manifests" / "champions.json"),
                _read_json(root / "manifests" / "champions_large.json"),
            ),
        )
    ]
    track_l, reported = track_l_markdown(_read_json(root / "results" / "large_results.json"))
    sections.append(Section("track_l", "Track L hypotheses", "markdown", track_l))
    sections += selection_sections(root)
    for name, label in DOCUMENTS:
        path = root / name
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        sections.append(Section(f"doc:{name}", label, "markdown", text))
    figures = root / "figures"
    for path in sorted(figures.glob("*.png")) if figures.is_dir() else []:
        label = "Figure: " + path.stem.replace("_", " ")
        sections.append(Section(f"figure:{path.name}", label, "figure", path=path))
    return Arena2(True, tuple(sections), reported)
