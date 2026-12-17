"""The second arena's result in one small file, and the command that prints it.

`build` reads the result files and keeps what a reader asks for first: who was compared, what each
model lost, and the six pre-specified comparisons. `econosim arena2` prints it and the web page
shows it.
Standard library only, so neither needs the research packages the study was run with.

`python -m prometheus.arena.v2.summary --write` rebuilds the file from the results.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
OUTPUT = ROOT / "docs" / "arena_v2"
SUMMARY = ROOT / "frontend" / "src" / "data" / "arena-v2.json"
RESULT_FILES = (
    "classical_results.json",
    "deep_learning_results.json",
    "hybrid_results.json",
    "quantum_results.json",
)
TITLES = {
    "n1_inflation": "Inflation, 18 countries",
    "n2_volatility": "Realised volatility, 15 portfolios",
    "n3_return": "Excess return, 15 portfolios",
    "e_recession": "US recession",
    "e_inflation": "US inflation",
    "e_volatility": "S&P 500 volatility",
    "e_market_return": "US market return",
}
ROLES = {"C": "best classical", "D": "best deep", "H": "best hybrid"}


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def build(output: Path = OUTPUT) -> dict[str, Any]:
    """From `results/` and `manifests/champions.json`; no number is computed here."""
    champions = _read(output / "manifests" / "champions.json")
    comparisons = _read(output / "results" / "statistical_comparisons.json")
    tables: dict[str, dict[str, Any]] = {}
    evidence: dict[str, str] = {}
    for filename in RESULT_FILES:
        for problem, block in _read(output / "results" / filename).items():
            tables.setdefault(problem, {}).update(block["models"])
            evidence[problem] = block["evidence"]
    problems: list[dict[str, Any]] = []
    for name, title in TITLES.items():
        if name not in tables:
            continue
        roles = {champions[name][role]: role for role in ROLES}
        models = [
            {
                "model": key,
                "role": roles.get(key, ""),
                "validationLoss": round(row["validation_loss"], 6),
                "testLoss": round(row["test_loss"], 6),
                "skill": round(row["skill_vs_basic"], 4),
            }
            for key, row in tables[name].items()
            if ":" not in key
        ]
        models.sort(key=lambda m: (m["testLoss"], m["model"]))
        problems.append(
            {
                "name": name,
                "title": title,
                "evidence": evidence[name],
                "basicRule": next(iter(tables[name].values()))["basic_rule"],
                "models": models,
            }
        )
    hypotheses = [
        {
            "id": key,
            "problem": row["problem"],
            "model": row["model"],
            "against": row["against"],
            "expected": row["written_expectation"],
            "difference": round(row["relative_difference"], 6),
            "pHolm": round(row["p_holm"], 6),
            "decision": row["decision"],
        }
        for key, row in sorted(comparisons["hypotheses"].items())
    ]
    return {"problems": problems, "hypotheses": hypotheses}


def render(summary: dict[str, Any], *, top: int = 10) -> str:
    lines = [
        "Model arena, second study. Recorded results; nothing is fitted by this command.",
        "Research evidence only: not a forecasting product and not investment advice.",
        "",
        "Six comparisons written down before any test prediction "
        "(negative: the first model is more accurate):",
    ]
    for h in summary["hypotheses"]:
        against = h["against"].replace(":classical", " with a classical layer for the circuit")
        p = "<0.001" if h["pHolm"] < 0.001 else f"{h['pHolm']:.3f}"
        lines.append(
            f"  {h['id']}  {TITLES[h['problem']]}: {h['model']} vs {against}: "
            f"{100 * h['difference']:+.1f}%, Holm p {p}, {h['decision']}"
        )
    for problem in summary["problems"]:
        shown = problem["models"][:top]
        shown += [m for m in problem["models"][top:] if m["role"]]
        lines += [
            "",
            f"{problem['title']} [{problem['evidence']}]",
            f"  skill is against the basic rule `{problem['basicRule']}`",
            f"  {'model':<22}{'test loss':>12}{'skill':>9}",
        ]
        lines += [
            f"  {m['model']:<22}{m['testLoss']:>12.4f}{100 * m['skill']:>+8.1f}%"
            + (f"  {ROLES[m['role']]} (named on validation)" if m["role"] else "")
            for m in shown
        ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="econosim arena2", description="Print the recorded result of the second model arena."
    )
    parser.add_argument("--top", type=int, default=10, help="models shown per problem")
    parser.add_argument("--write", action="store_true", help="rebuild the summary from the results")
    arguments = parser.parse_args(argv)
    if arguments.write:
        SUMMARY.parent.mkdir(parents=True, exist_ok=True)
        SUMMARY.write_text(json.dumps(build(), indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print("written", SUMMARY)
        return 0
    if not SUMMARY.is_file():
        print(
            "econosim arena2: the recorded result is in the source checkout "
            "(frontend/src/data/arena-v2.json), which was not found.",
            file=sys.stderr,
        )
        return 2
    print(render(_read(SUMMARY), top=arguments.top), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
