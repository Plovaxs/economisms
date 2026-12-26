"""Version 2 of the task-to-model assignments, from Track L (docs/model_selection/PROTOCOL.md 7).

The rules are version 1's (`assign`): the champion is the lowest validation loss, now the
300-draw validation losses of `docs/arena_v2/manifests/champions_large.json`. Every eligible model
is compared with the problem's basic rule on monthly test losses, Holm's correction runs within
each problem and then over the problems' champions, and the status follows from that decision.
The test losses are those of the Track L evaluation at 300 draws. Basic rules and econometric
models were not searched again: theirs are the track B predictions, as in the Track L hypotheses.

Track L covered the three primary problems (N1 to N3). The exploratory problems keep their version
1 entries (their comparisons with the basic rule are reused, not recomputed); Holm's correction
over the problems is recomputed over all seven, as version 1 did.

Run with `python -m prometheus.selection.assign_v2` after `large_eval report`; it adds version 2
to `docs/model_selection/assignments.json` and never edits version 1. It reads test predictions,
so it refuses to run unless the Track L champions file is committed and unchanged.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from prometheus.arena.v2 import large, large_eval, statistics, study
from prometheus.selection import assign

V1_DETAIL = assign.OUTPUT / "results" / "assignment_v1.json"
SOURCE = "arena_v2 Track L (300-draw selections, evaluated with seeds 0-4)"
NOTE = (
    "Version 2 (PROTOCOL.md section 7): champions from the 300-draw validation losses; test "
    "comparisons from the Track L evaluation; the exploratory problems carry version 1's entries."
)


def monthly_loader(
    problem: str,
    planned: Sequence[Mapping[str, Any]],
    *,
    work: Path = large.WORK_L,
    track_b: Path = study.WORK,
) -> tuple[Any, Any]:
    """(monthly test loss of a model at 300 draws, its mean test loss and seed spread)."""
    from prometheus.arena.v2 import measures, problems

    built = problems.build(problem)
    data = problems.scaled(built)
    mine = [j for j in planned if j["problem"] == problem and j["draws"] == large.TRIALS_L]
    cache: dict[str, np.ndarray] = {}

    def per_seed(model: str) -> np.ndarray:
        if model not in cache:
            if assign.family_of(model) in ("basic", "econometric"):
                job: Mapping[str, Any] = {
                    "problem": problem,
                    "model": model,
                    "draws": 0,
                    "same_as": "track_b",
                }
            else:
                found = [j for j in mine if j["model"] == model]
                if not found:
                    raise large_eval.OrderError(f"{problem}/{model}: no 300-draw job")
                job = found[0]
            test = large_eval.predictions(job, model, work, track_b)["test"]
            cache[model] = np.stack(
                [
                    measures.monthly(
                        built, built.test, measures.losses(built, data, built.test, f)
                    )[1]
                    for f in test
                ]
            )
        return cache[model]

    def monthly(model: str) -> np.ndarray:
        result: np.ndarray = per_seed(model).mean(axis=0)
        return result

    def measured(model: str) -> dict[str, Any]:
        seeds = per_seed(model).mean(axis=1)
        return {"test_loss": float(monthly(model).mean()), "seed_loss_sd": float(np.std(seeds))}

    return monthly, measured


def selection_dirs(problem: str, name: str) -> Path:
    """Where a model's chosen setting is recorded: Track L for searched models, track B else."""
    if assign.family_of(name) in ("basic", "econometric"):
        return study.SELECTION
    for folder in (large.MANIFESTS / "selection_large_3000", large.MANIFESTS / "selection_large"):
        if (folder / f"{problem}__{name}.json").is_file():
            return folder
    return large.MANIFESTS / "selection_large"


def compute(
    *,
    champions_path: Path = large_eval.CHAMPIONS_L,
    v1_detail: Path = V1_DETAIL,
    planned: Sequence[Mapping[str, Any]] | None = None,
    costs_path: Path = study.OUTPUT / "results" / "computational_costs.json",
    resamples: int = statistics.RESAMPLES,
    check: bool = True,
) -> list[dict[str, Any]]:
    if check:
        large_eval.check_order(champions_path)
    recorded = json.loads(champions_path.read_text(encoding="utf-8"))["panels"]
    v1 = {p["problem"]: p for p in json.loads(v1_detail.read_text(encoding="utf-8"))["problems"]}
    costs = json.loads(costs_path.read_text(encoding="utf-8"))
    jobs = list(planned) if planned is not None else large_eval.jobs()
    per_problem: list[dict[str, Any]] = []
    for problem, entry in v1.items():
        if problem not in recorded:
            carried = {
                k: v for k, v in entry.items() if k not in ("champion_against_basic", "status")
            }
            carried["carried_from_version"] = "1"
            per_problem.append(carried)
            continue
        monthly, measured = monthly_loader(problem, jobs)
        validation = recorded[problem]["validation_losses_300"]
        record = {name: measured(name) for name in validation}
        found = assign.problem_assignment(
            problem,
            monthly=monthly,
            basic=entry["basic_rule"],
            validation=validation,
            record=record,
            costs=costs.get(problem, {}),
            selection=large.MANIFESTS / "selection_large",
            resamples=resamples,
        )
        champion = found["champion"]
        found["champion_hyperparameters"] = assign._hyperparameters(
            problem, champion, selection_dirs(problem, champion)
        )
        found["draws"] = large.TRIALS_L
        found["version_1_champion"] = entry["champion"]
        per_problem.append(found)
    return assign.finish(per_problem)


def changes(
    per_problem: Sequence[Mapping[str, Any]], v1_detail: Path = V1_DETAIL
) -> list[dict[str, Any]]:
    """What moved from version 1, per problem (the report section 7 asks for)."""
    v1 = {p["problem"]: p for p in json.loads(v1_detail.read_text(encoding="utf-8"))["problems"]}
    out = []
    for entry in per_problem:
        old = v1[entry["problem"]]
        out.append(
            {
                "problem": entry["problem"],
                "champion_v1": old["champion"],
                "champion_v2": entry["champion"],
                "status_v1": old["status"],
                "status_v2": entry["status"],
                "changed": old["champion"] != entry["champion"] or old["status"] != entry["status"],
                "carried": "carried_from_version" in entry,
            }
        )
    return out


def main() -> int:  # pragma: no cover - writes the committed manifest
    per_problem = compute()
    manifest = assign.write(per_problem, source=SOURCE, note=NOTE)
    print(f"active version {manifest['active']}")
    for row in changes(per_problem):
        mark = "changed" if row["changed"] else "same"
        print(
            f"{row['problem']}: {row['champion_v1']} -> {row['champion_v2']} "
            f"({row['status_v1']} -> {row['status_v2']}) {mark}"
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
