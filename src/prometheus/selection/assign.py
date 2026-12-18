"""Task-to-model assignments from the second model arena's records (protocol sections 4, 5 and 7).

Champions come from validation losses only (`manifests/champions.json`). Test losses enter only
the comparison with the basic rule that sets an assignment's status, and the descriptive
multi-objective ranking, which never changes a champion or a status. Nothing here fits a model.

Run with `python -m prometheus.selection assign`; it writes `docs/model_selection/assignments.json`
(the versioned manifest the router reads) and `docs/model_selection/results/assignment_v<N>.json`.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from prometheus.arena import inference
from prometheus.arena.v2 import models, problems, report, statistics, study
from prometheus.selection import tasks

OUTPUT = Path(__file__).resolve().parents[3] / "docs" / "model_selection"
MANIFEST = OUTPUT / "assignments.json"
RESULTS_FILES = ("classical", "deep_learning", "hybrid", "quantum")
PROFILES: dict[str, dict[str, float]] = {
    "forecasting": {"loss": 0.6, "seed_spread": 0.2, "fit_time": 0.1, "coverage_error": 0.1},
    "risk": {"loss": 0.5, "seed_spread": 0.2, "fit_time": 0.1, "coverage_error": 0.2},
    "classification": {"loss": 0.7, "seed_spread": 0.2, "fit_time": 0.1, "coverage_error": 0.0},
}
PROFILE_OF = {
    "n1_inflation": "forecasting",
    "e_inflation": "forecasting",
    "n3_return": "forecasting",
    "e_market_return": "forecasting",
    "n2_volatility": "risk",
    "e_volatility": "risk",
    "e_recession": "classification",
}
MEASURES = ("loss", "seed_spread", "fit_time", "coverage_error")
GRID_STEP = 0.1


def family_of(name: str) -> str:
    return models.family(name)


def challengers(validation: Mapping[str, float], champion: str, limit: int = 3) -> list[str]:
    """The best model by validation loss of each family other than the champion's, in that order."""
    seen = {family_of(champion)}
    chosen: list[str] = []
    for name in sorted(validation, key=lambda n: (validation[n], n)):
        family = family_of(name)
        if family in seen:
            continue
        seen.add(family)
        chosen.append(name)
        if len(chosen) == limit:
            break
    return chosen


def status_of(track: str, champion_is_basic: bool, decision: str | None) -> str:
    """Protocol section 5. `decision` is the champion against the basic rule after Holm."""
    if champion_is_basic or decision != "better":
        return "basic_rule_only"
    return "provisional" if track == "N" else "experimental"


def _ranks(values: Sequence[float | None]) -> np.ndarray:
    """1 for the smallest; a missing value ranks last (ties share their mean rank)."""
    filled = np.array([np.inf if v is None else float(v) for v in values])
    order = np.argsort(filled, kind="stable")
    ranks = np.empty(len(filled))
    ranks[order] = np.arange(1, len(filled) + 1)
    for value in np.unique(filled):
        same = filled == value
        ranks[same] = ranks[same].mean()
    return ranks


def weight_grid(step: float = GRID_STEP, size: int = len(MEASURES)) -> list[tuple[float, ...]]:
    """Every weight vector on the simplex with the given step."""
    units = round(1 / step)
    vectors = []
    for cut in itertools.product(range(units + 1), repeat=size - 1):
        if sum(cut) <= units:
            vectors.append(tuple(c / units for c in (*cut, units - sum(cut))))
    return vectors


def rank(
    table: Mapping[str, Mapping[str, float | None]], weights: Mapping[str, float]
) -> list[str]:
    """Models from best to worst by the weighted sum of their per-measure ranks."""
    names = sorted(table)
    score = np.zeros(len(names))
    for measure in MEASURES:
        score += weights[measure] * _ranks([table[n][measure] for n in names])
    return [names[i] for i in np.lexsort((np.arange(len(names)), score))]


def pareto(table: Mapping[str, Mapping[str, float | None]], a: str, b: str) -> list[str]:
    """Models that no other model beats on both `a` and `b` (lower is better; gaps left out)."""
    points: dict[str, tuple[float, float]] = {}
    for name, value in table.items():
        x, y = value[a], value[b]
        if x is not None and y is not None:
            points[name] = (x, y)
    front = []
    for name, (x, y) in points.items():
        dominated = any(
            (ox <= x and oy <= y) and (ox < x or oy < y)
            for other, (ox, oy) in points.items()
            if other != name
        )
        if not dominated:
            front.append(name)
    return sorted(front, key=lambda n: points[n])


def sensitivity(table: Mapping[str, Mapping[str, float | None]]) -> dict[str, float]:
    """Share of the weight grid under which each model ranks first."""
    grid = weight_grid()
    wins: dict[str, int] = {}
    for vector in grid:
        top = rank(table, dict(zip(MEASURES, vector, strict=True)))[0]
        wins[top] = wins.get(top, 0) + 1
    return {name: count / len(grid) for name, count in sorted(wins.items())}


def recorded(problem: str, results: Path) -> dict[str, dict[str, Any]]:
    """Every model's recorded test measures on the problem (controls left out)."""
    merged: dict[str, dict[str, Any]] = {}
    for stem in RESULTS_FILES:
        block = json.loads((results / f"{stem}_results.json").read_text(encoding="utf-8"))
        for name, value in block[problem]["models"].items():
            if ":" not in name:
                merged[name] = value
    return merged


def measures_table(
    problem: str, eligible: Sequence[str], record: Mapping[str, Mapping[str, Any]], costs: Any
) -> dict[str, dict[str, float | None]]:
    table: dict[str, dict[str, float | None]] = {}
    for name in eligible:
        value = record.get(name, {})
        coverage = value.get("coverage90")
        table[name] = {
            "loss": value.get("test_loss"),
            "seed_spread": value.get("seed_loss_sd"),
            "fit_time": costs.get(name, {}).get("fit_seconds"),
            "coverage_error": None if coverage is None else abs(coverage - 0.9),
        }
    return table


def _hyperparameters(problem: str, name: str, selection: Path) -> Any:
    path = selection / f"{problem}__{name}.json"
    if not path.is_file():
        return None if family_of(name) == "basic" else "not recorded"
    chosen = json.loads(path.read_text(encoding="utf-8"))
    if "B" in chosen:
        return chosen["B"].get("params")
    return "chosen per series on validation; see the selection file"


def problem_assignment(
    problem: str,
    *,
    monthly: Callable[[str], np.ndarray],
    basic: str,
    validation: Mapping[str, float],
    record: Mapping[str, Mapping[str, Any]],
    costs: Mapping[str, Any],
    selection: Path,
    resamples: int = statistics.RESAMPLES,
) -> dict[str, Any]:
    """Champion, challengers, every model against the basic rule, and the descriptive ranking."""
    eligible = sorted(validation)
    champion = min(eligible, key=lambda n: (validation[n], n))
    reference = monthly(basic)
    against: dict[str, dict[str, Any]] = {}
    others = [n for n in eligible if n != basic]
    compared = {n: statistics.compare(monthly(n), reference, resamples=resamples) for n in others}
    adjusted = inference.holm_adjust([compared[n]["p_value"] for n in others])
    for name, p in zip(others, adjusted, strict=True):
        against[name] = compared[name] | {
            "holm_p_within_problem": p,
            "decision": statistics.decide(compared[name], p),
        }
    table = measures_table(problem, eligible, record, costs)
    profile = PROFILE_OF[problem]
    return {
        "problem": problem,
        "track": "E" if problem in problems.EXPLORATORY else "N",
        "basic_rule": basic,
        "champion": champion,
        "champion_family": family_of(champion),
        "champion_validation_loss": validation[champion],
        "champion_test_loss": record.get(champion, {}).get("test_loss"),
        "champion_hyperparameters": _hyperparameters(problem, champion, selection),
        "challengers": [
            {
                "model": name,
                "family": family_of(name),
                "validation_loss": validation[name],
                "test_loss": record.get(name, {}).get("test_loss"),
            }
            for name in challengers(validation, champion)
        ],
        "against_basic_rule": against,
        "rejected": sorted(n for n, v in against.items() if v["decision"] == "worse"),
        "test_months": int(len(reference)),
        "ranking": {
            "profile": profile,
            "weights": PROFILES[profile],
            "order": rank(table, PROFILES[profile])[:10],
            "pareto_loss_fit_time": pareto(table, "loss", "fit_time"),
            "first_place_share": sensitivity(table),
            "measures": table,
        },
    }


def finish(per_problem: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Holm over the champions' comparisons with their basic rules (protocol 5), then status."""
    tested = [a for a in per_problem if a["champion"] != a["basic_rule"]]
    adjusted = inference.holm_adjust(
        [a["against_basic_rule"][a["champion"]]["p_value"] for a in tested]
    )
    for entry, p in zip(tested, adjusted, strict=True):
        result = entry["against_basic_rule"][entry["champion"]]
        entry["champion_against_basic"] = {
            key: result[key]
            for key in (
                "relative_difference",
                "interval95_low",
                "interval95_high",
                "p_value",
                "diebold_mariano_p",
            )
        } | {"holm_p_over_problems": p, "decision": statistics.decide(result, p)}
    for entry in per_problem:
        is_basic = entry["champion"] == entry["basic_rule"]
        decision = None if is_basic else entry["champion_against_basic"]["decision"]
        entry["status"] = status_of(entry["track"], is_basic, decision)
    return per_problem


def by_task(per_problem: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The assignment matrix: one row per (task, problem); tasks without a problem say why."""
    found = {a["problem"]: a for a in per_problem}
    rows: list[dict[str, Any]] = []
    for task in tasks.TASKS:
        if not task.problems:
            rows.append(
                {
                    "task": task.id,
                    "name": task.name,
                    "task_status": task.status,
                    "problem": None,
                    "status": "insufficient_evidence",
                    "related": list(task.related),
                    "note": task.note,
                }
            )
            continue
        for problem in task.problems:
            entry = found.get(problem)
            if entry is None:
                rows.append(
                    {
                        "task": task.id,
                        "name": task.name,
                        "task_status": task.status,
                        "problem": problem,
                        "status": "insufficient_evidence",
                        "related": list(task.related),
                        "note": "not evaluated in this version",
                    }
                )
                continue
            rows.append(
                {
                    "task": task.id,
                    "name": task.name,
                    "task_status": task.status,
                    "problem": problem,
                    "status": entry["status"],
                    "champion": entry["champion"],
                    "challengers": [c["model"] for c in entry["challengers"]],
                    "basic_rule": entry["basic_rule"],
                    "related": list(task.related),
                    "note": task.note,
                }
            )
    return rows


def compute(
    names: Sequence[str] = (*problems.PANELS, *problems.EXPLORATORY),
    *,
    work: Path = study.WORK,
    results: Path = study.OUTPUT / "results",
    selection: Path = study.SELECTION,
    champions: Path = study.CHAMPIONS,
    resamples: int = statistics.RESAMPLES,
) -> list[dict[str, Any]]:
    chosen = json.loads(champions.read_text(encoding="utf-8"))
    costs = json.loads((results / "computational_costs.json").read_text(encoding="utf-8"))
    per_problem = []
    for name in names:
        loaded = report.load(name, work)
        per_problem.append(
            problem_assignment(
                name,
                monthly=loaded.monthly,
                basic=report.baseline_of(loaded),
                validation=chosen[name]["validation_losses"],
                record=recorded(name, results),
                costs=costs[name],
                selection=selection,
                resamples=resamples,
            )
        )
    return finish(per_problem)


def write(
    per_problem: list[dict[str, Any]],
    *,
    output: Path = OUTPUT,
    source: str,
    note: str,
) -> dict[str, Any]:
    """Add a new version to the manifest (never edit an old one) and make it the active one."""
    manifest_path = output / "assignments.json"
    manifest: dict[str, Any] = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else {"active": None, "versions": {}, "history": []}
    )
    assignments = {
        a["problem"]: {
            "status": a["status"],
            "champion": a["champion"],
            "champion_family": a["champion_family"],
            "basic_rule": a["basic_rule"],
            "challengers": [c["model"] for c in a["challengers"]],
            "rejected": a["rejected"],
            "hyperparameters": a["champion_hyperparameters"],
        }
        for a in per_problem
    }
    for existing in manifest["versions"].values():
        if existing["source"] == source and existing["assignments"] == assignments:
            return manifest  # the same evidence gives the same version; never a duplicate
    version = str(1 + max((int(v) for v in manifest["versions"]), default=0))
    detail = output / "results" / f"assignment_v{version}.json"
    study._write(detail, {"version": version, "source": source, "problems": per_problem})
    manifest["versions"][version] = {
        "source": source,
        "note": note,
        "detail": str(detail.relative_to(output)),
        "assignments": assignments,
        "matrix": by_task(per_problem),
    }
    manifest["history"].append(
        {"action": "add", "version": version, "previous": manifest["active"]}
    )
    manifest["active"] = version
    study._write(manifest_path, manifest)
    return manifest
