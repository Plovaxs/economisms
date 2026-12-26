"""Regime split of the champions (docs/model_selection/ROBUSTNESS_PROTOCOL.md, item 85).

Exploratory: it reuses the Track L test predictions that assignments version 2 was computed from,
splits the test months three ways decided without a model's losses (time halves; turbulence above
the training months' 80th percentile; the months hardest for the basic rule) and describes each
model against the basic rule in each group. Nothing is refitted and nothing is decided.

`python -m prometheus.selection.robustness` writes `docs/model_selection/results/regime_split.json`
and `docs/model_selection/REGIME_SPLIT.md`.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from prometheus.arena.v2 import statistics
from prometheus.selection import router

OUTPUT = router.MANIFEST.parent
PROBLEMS = ("n1_inflation", "n2_volatility", "n3_return")
ROLES = ("C300", "D300", "H300")
TURBULENCE_QUANTILE = 0.8
HARD_SHARE = 0.2
MIN_MONTHS = 12
SPLITS = {
    "S1_time": ("first half of the test months", "second half"),
    "S2_turbulence": ("turbulent (above the training 80th percentile)", "calm"),
    "S3_hard_for_basic_rule": ("hardest 20% for the basic rule", "the rest"),
}


def turbulence(target: np.ndarray, series: np.ndarray, scale: np.ndarray, train: np.ndarray) -> Any:
    """Per sample: |target - the series' training median| / the sample's scale."""
    median = {
        int(s): float(np.median(target[train][series[train] == s])) for s in np.unique(series)
    }
    centre = np.array([median.get(int(s), np.nan) for s in series])
    return np.abs(target - centre) / scale


def masks(
    test_turbulence: np.ndarray, train_turbulence: np.ndarray, basic: np.ndarray
) -> dict[str, np.ndarray]:
    """The first group of each split over the test months (True: in the first group)."""
    n = len(basic)
    first = np.zeros(n, dtype=bool)
    first[: n // 2] = True
    threshold = float(np.quantile(train_turbulence, TURBULENCE_QUANTILE))
    hard = np.zeros(n, dtype=bool)
    hard[np.argsort(-basic, kind="stable")[: math.ceil(HARD_SHARE * n)]] = True
    return {
        "S1_time": first,
        "S2_turbulence": test_turbulence > threshold,
        "S3_hard_for_basic_rule": hard,
    }


def describe(
    model: np.ndarray, basic: np.ndarray, group: np.ndarray, resamples: int = statistics.RESAMPLES
) -> dict[str, Any]:
    months = int(group.sum())
    if months < MIN_MONTHS:
        return {"months": months, "note": "too few months"}
    result = statistics.compare(model[group], basic[group], resamples=resamples)
    reference = float(basic[group].mean())
    return {
        "months": months,
        "relative_difference": result["relative_difference"],
        "interval90_low": result["interval90_low"] / reference,
        "interval90_high": result["interval90_high"] / reference,
    }


def split_problem(
    monthly: Callable[[str], np.ndarray],
    models: Mapping[str, Sequence[str]],
    basic_rule: str,
    test_turbulence: np.ndarray,
    train_turbulence: np.ndarray,
    resamples: int = statistics.RESAMPLES,
) -> dict[str, Any]:
    """`models`: model name -> its roles (champion, C300, ...)."""
    basic = monthly(basic_rule)
    groups = masks(test_turbulence, train_turbulence, basic)
    result: dict[str, Any] = {
        "basic_rule": basic_rule,
        "test_months": len(basic),
        "group_months": {k: int(v.sum()) for k, v in groups.items()},
        "models": {},
    }
    for name, roles in models.items():
        losses = monthly(name)
        entry: dict[str, Any] = {
            "roles": list(roles),
            "whole_test": describe(losses, basic, np.ones(len(basic), dtype=bool), resamples),
        }
        for split, group in groups.items():
            entry[split] = {
                "first": describe(losses, basic, group, resamples),
                "second": describe(losses, basic, ~group, resamples),
            }
        result["models"][name] = entry
    return result


def models_of(
    problem: str, assignment: Mapping[str, Any], champions: Mapping[str, Any]
) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {assignment["champion"]: ["champion"]}
    for role in ROLES:
        found.setdefault(champions[problem][role], []).append(role)
    return found


def compute(resamples: int = statistics.RESAMPLES) -> dict[str, Any]:  # pragma: no cover
    """The heavy part: loads the problems and the Track L predictions (numerical libraries)."""
    from prometheus.arena.v2 import large_eval, measures, problems
    from prometheus.selection import assign_v2

    manifest = router.load(OUTPUT / "assignments.json")
    info = manifest["versions"]["2"]
    detail = json.loads((OUTPUT / info["detail"]).read_text(encoding="utf-8"))["problems"]
    by_problem = {d["problem"]: d for d in detail}
    champions = json.loads(large_eval.CHAMPIONS_L.read_text(encoding="utf-8"))["panels"]
    jobs = large_eval.jobs()
    found: dict[str, Any] = {}
    for problem in PROBLEMS:
        built = problems.build(problem)
        data = problems.scaled(built)
        per_sample = turbulence(built.target, built.series, data.scale, built.train)
        test = measures.monthly(built, built.test, per_sample[built.test])[1]
        train = measures.monthly(built, built.train, per_sample[built.train])[1]
        monthly, _ = assign_v2.monthly_loader(problem, jobs)
        found[problem] = split_problem(
            monthly,
            models_of(problem, by_problem[problem], champions),
            by_problem[problem]["basic_rule"],
            test,
            train,
            resamples,
        )
    return {
        "rules": "docs/model_selection/ROBUSTNESS_PROTOCOL.md",
        "exploratory": True,
        "assignments_version": "2",
        "problems": found,
    }


def _cell(value: Mapping[str, Any]) -> str:
    if "relative_difference" not in value:
        return f"{value['note']} ({value['months']})"
    return (
        f"{100 * value['relative_difference']:+.1f}% "
        f"[{100 * value['interval90_low']:+.1f}, {100 * value['interval90_high']:+.1f}]"
    )


def render(result: Mapping[str, Any]) -> str:
    lines = [
        "# Regime split of the champions (exploratory)",
        "",
        "Research evidence only. Generated by `python -m prometheus.selection.robustness` from "
        "[results/regime_split.json](results/regime_split.json) under the rules in "
        "[ROBUSTNESS_PROTOCOL.md](ROBUSTNESS_PROTOCOL.md), which were committed before any number "
        "here was computed. Each cell: relative difference of the model's mean monthly test loss "
        "from the basic rule's over that group of months (negative: the model is more accurate), "
        "with an approximate 90% block-bootstrap interval. Nothing here changes a champion, a "
        "status or a decision; the test predictions had been read for assignments version 2.",
    ]
    for problem, entry in result["problems"].items():
        months = entry["group_months"]
        lines += [
            "",
            f"## {problem} (basic rule `{entry['basic_rule']}`, "
            f"{entry['test_months']} test months)",
            "",
            "| Model (roles) | Whole test | "
            + " | ".join(
                f"{split.split('_', 1)[0]} {names[0]} ({months[split]}) | "
                f"{split.split('_', 1)[0]} {names[1]} ({entry['test_months'] - months[split]})"
                for split, names in SPLITS.items()
            )
            + " |",
            "|" + "---|" * (2 + 2 * len(SPLITS)),
        ]
        order = ("champion", *ROLES)
        ranked = sorted(
            entry["models"].items(),
            key=lambda kv: min(
                order.index(r) if r in order else len(order) for r in kv[1]["roles"]
            ),
        )
        for model, values in ranked:
            cells = [f"`{model}` ({', '.join(values['roles'])})", _cell(values["whole_test"])]
            for split in SPLITS:
                cells += [_cell(values[split]["first"]), _cell(values[split]["second"])]
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(output: Path = OUTPUT, result: Mapping[str, Any] | None = None) -> int:
    computed = compute() if result is None else result
    (output / "results").mkdir(parents=True, exist_ok=True)
    (output / "results" / "regime_split.json").write_text(
        json.dumps(computed, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output / "REGIME_SPLIT.md").write_text(render(computed), encoding="utf-8")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
