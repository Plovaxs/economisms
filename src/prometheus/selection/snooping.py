"""Data snooping and block length (docs/model_selection/SNOOPING_PROTOCOL.md).

A robustness check of assignments version 2, on Track L test data that had been read:

- `spa`: Hansen's test of superior predictive ability over every model against the basic rule,
  with Politis and Romano's stationary bootstrap (`stationary_means`); lower, consistent and upper
  p-values (the upper one is White's reality check with studentised differences);
- `against_basic` and `over_problems`: the version 2 comparisons redone with another block length,
  Holm within a problem for the rejected list and over the seven problems for the statuses.

Nothing here changes an assignment. `python -m prometheus.selection.snooping` writes
`docs/model_selection/results/snooping.json` and `docs/model_selection/SNOOPING.md`.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from prometheus.arena import inference
from prometheus.arena.v2 import statistics
from prometheus.selection import assign, router

OUTPUT = router.MANIFEST.parent
PROBLEMS = ("n1_inflation", "n2_volatility", "n3_return")
MEAN_BLOCKS = (12, 6, 24)
BLOCKS = (12, 6, 24)
CHUNK = 500


def stationary_indices(n: int, mean_block: float, size: int, rng: np.random.Generator) -> Any:
    """(size, n) month indices: each month starts a new block with probability 1 / mean_block,
    else continues the previous one (circularly)."""
    if n < 1 or mean_block < 1:
        raise ValueError("need at least one month and a mean block of at least one month")
    new = rng.random((size, n)) < 1.0 / mean_block
    new[:, 0] = True
    starts = rng.integers(0, n, size=(size, n))
    index = np.empty((size, n), dtype=np.int64)
    index[:, 0] = starts[:, 0]
    for t in range(1, n):
        index[:, t] = np.where(new[:, t], starts[:, t], (index[:, t - 1] + 1) % n)
    return index


def stationary_means(
    values: np.ndarray, mean_block: float, resamples: int, rng: np.random.Generator
) -> np.ndarray:
    """(resamples, columns) bootstrap means of (months, columns) values; the same months are drawn
    for every column, so the dependence between columns is kept."""
    n, columns = values.shape
    out = np.empty((resamples, columns))
    for start in range(0, resamples, CHUNK):
        size = min(CHUNK, resamples - start)
        out[start : start + size] = values[stationary_indices(n, mean_block, size, rng)].mean(
            axis=1
        )
    return out


def spa(
    benchmark: np.ndarray,
    models: np.ndarray,
    names: Sequence[str],
    *,
    mean_block: float = 12,
    resamples: int = statistics.RESAMPLES,
    seed: int = 0,
) -> dict[str, Any]:
    """Hansen (2005): is any column of `models` (months, models) more accurate than `benchmark`?"""
    n = len(benchmark)
    if models.shape != (n, len(names)) or n < 3:
        raise ValueError("models must be (months, names) with at least three months")
    difference = benchmark[:, None] - models  # positive: the model was more accurate
    mean = difference.mean(axis=0)
    boot = stationary_means(difference, mean_block, resamples, np.random.default_rng(seed))
    omega = np.sqrt(n * boot.var(axis=0))
    usable = omega > 0.0
    result: dict[str, Any] = {
        "models": len(names),
        "models_used": int(usable.sum()),
        "mean_block": mean_block,
        "resamples": resamples,
    }
    if not usable.any():
        return result | {"statistic": 0.0, "p_lower": 1.0, "p_consistent": 1.0, "p_upper": 1.0}
    m, w = mean[usable], omega[usable]
    t = math.sqrt(n) * m / w
    statistic = max(0.0, float(t.max()))
    centred = boot[:, usable] - m
    kept = t >= -math.sqrt(2.0 * math.log(math.log(n)))
    shifts = {"p_lower": np.minimum(m, 0.0), "p_consistent": np.where(kept, 0.0, m), "p_upper": 0.0}
    for key, shift in shifts.items():
        t_star = np.maximum(0.0, (math.sqrt(n) * (centred + shift) / w).max(axis=1))
        result[key] = (int(np.sum(t_star >= statistic)) + 1) / (resamples + 1)
    best = int(np.argmax(t))
    used = [name for name, ok in zip(names, usable, strict=True) if ok]
    return result | {
        "statistic": statistic,
        "best_model": used[best],
        "best_relative_difference": float(-m[best] / benchmark.mean()),
    }


def against_basic(
    basic: np.ndarray,
    losses: Mapping[str, np.ndarray],
    block: int,
    resamples: int = statistics.RESAMPLES,
) -> dict[str, dict[str, Any]]:
    """Every model against the basic rule with one block length, Holm within the problem."""
    compared = {
        name: statistics.compare(loss, basic, block=block, resamples=resamples)
        for name, loss in losses.items()
    }
    adjusted = inference.holm_adjust([r["p_value"] for r in compared.values()])
    return {
        name: {
            "relative_difference": r["relative_difference"],
            "p_value": r["p_value"],
            "holm_p_within_problem": p,
            "decision": statistics.decide(r, p),
            "result": r,
        }
        for (name, r), p in zip(compared.items(), adjusted, strict=True)
    }


def over_problems(
    champions: Mapping[str, Mapping[str, Any]],
    recorded: Mapping[str, float],
    tracks: Mapping[str, str],
) -> dict[str, dict[str, Any]]:
    """Holm over the champions' p-values (recomputed for `champions`, as recorded for the rest),
    then the decision and the status of each recomputed problem (PROTOCOL.md section 5)."""
    names = [*champions, *recorded]
    adjusted = inference.holm_adjust(
        [champions[n]["p_value"] for n in champions] + [recorded[n] for n in recorded]
    )
    out: dict[str, dict[str, Any]] = {}
    for name, p in zip(names, adjusted, strict=True):
        if name in champions:
            decision = statistics.decide(dict(champions[name]), p)
            out[name] = {
                "p_value": champions[name]["p_value"],
                "holm_p_over_problems": p,
                "decision": decision,
                "status": assign.status_of(tracks[name], False, decision),
            }
    return out


def sensitivity(
    monthly: Mapping[str, Mapping[str, np.ndarray]],
    detail: Sequence[Mapping[str, Any]],
    resamples: int = statistics.RESAMPLES,
) -> dict[str, Any]:
    """Per block: each recomputed problem's rejected list and the champions' statuses.

    `monthly`: problem -> model -> monthly test loss, the basic rule included. `detail`: the
    version 2 problems as recorded."""
    by_problem = {d["problem"]: d for d in detail}
    tested = [d for d in detail if d["champion"] != d["basic_rule"]]
    tracks = {d["problem"]: str(d["track"]) for d in detail}
    out: dict[str, Any] = {}
    for block in BLOCKS:
        within: dict[str, Any] = {}
        champions: dict[str, Any] = {}
        for problem, losses in monthly.items():
            entry = by_problem[problem]
            basic = entry["basic_rule"]
            others = {k: v for k, v in losses.items() if k != basic}
            found = against_basic(losses[basic], others, block, resamples)
            within[problem] = {
                "rejected": sorted(k for k, v in found.items() if v["decision"] == "worse"),
                "better": sorted(k for k, v in found.items() if v["decision"] == "better"),
            }
            if entry["champion"] != basic:
                champions[problem] = found[entry["champion"]]["result"]
            within[problem]["p_values"] = {k: v["p_value"] for k, v in found.items()}
        recorded = {
            d["problem"]: float(d["against_basic_rule"][d["champion"]]["p_value"])
            for d in tested
            if d["problem"] not in champions
        }
        statuses = over_problems(champions, recorded, tracks)
        for problem in within:
            within[problem]["champion"] = statuses.get(problem)
        out[str(block)] = within
    return out


def check_reproduces(found: Mapping[str, Any], detail: Sequence[Mapping[str, Any]]) -> None:
    """Block 12 must give the recorded version 2 p-values (protocol section 4)."""
    for entry in detail:
        problem = entry["problem"]
        if problem not in found["12"]:
            continue
        recomputed = found["12"][problem]["p_values"]
        recorded = {k: float(v["p_value"]) for k, v in entry["against_basic_rule"].items()}
        if set(recomputed) != set(recorded) or any(
            not math.isclose(recomputed[k], recorded[k], rel_tol=1e-12, abs_tol=1e-15)
            for k in recorded
        ):
            raise ValueError(f"{problem}: block 12 does not reproduce assignments version 2")


def compute(resamples: int = statistics.RESAMPLES) -> dict[str, Any]:  # pragma: no cover
    """The heavy part: loads the Track L predictions (numerical libraries)."""
    from prometheus.arena.v2 import large_eval
    from prometheus.selection import assign_v2

    info = router.load(OUTPUT / "assignments.json")["versions"]["2"]
    detail = json.loads((OUTPUT / info["detail"]).read_text(encoding="utf-8"))["problems"]
    by_problem = {d["problem"]: d for d in detail}
    champions = json.loads(large_eval.CHAMPIONS_L.read_text(encoding="utf-8"))["panels"]
    jobs = large_eval.jobs()
    monthly: dict[str, dict[str, np.ndarray]] = {}
    tests: dict[str, Any] = {}
    for problem in PROBLEMS:
        names = sorted(champions[problem]["validation_losses_300"])
        basic = by_problem[problem]["basic_rule"]
        if set(names) - {basic} != set(by_problem[problem]["against_basic_rule"]):
            raise ValueError(f"{problem}: the model set differs from assignments version 2")
        loader, _ = assign_v2.monthly_loader(problem, jobs)
        monthly[problem] = {name: loader(name) for name in names}
        others = [n for n in names if n != basic]
        matrix = np.column_stack([monthly[problem][n] for n in others])
        tests[problem] = {
            "basic_rule": basic,
            "test_months": int(matrix.shape[0]),
            "spa": {
                str(b): spa(
                    monthly[problem][basic], matrix, others, mean_block=b, resamples=resamples
                )
                for b in MEAN_BLOCKS
            },
        }
    holm = inference.holm_adjust([tests[p]["spa"]["12"]["p_consistent"] for p in PROBLEMS])
    for problem, p in zip(PROBLEMS, holm, strict=True):
        tests[problem]["spa_consistent_holm_over_problems"] = p
    found = sensitivity(monthly, detail, resamples)
    check_reproduces(found, detail)
    return {
        "rules": "docs/model_selection/SNOOPING_PROTOCOL.md",
        "robustness_check_of_seen_test_data": True,
        "assignments_version": "2",
        "spa": tests,
        "block_sensitivity": found,
    }


def _p(value: float) -> str:
    return f"{value:.4f}" if value >= 1e-4 else f"{value:.1e}"


def render(result: Mapping[str, Any]) -> str:
    lines = [
        "# Data snooping and block length (robustness check)",
        "",
        "Research evidence only. Generated by `python -m prometheus.selection.snooping` from "
        "[results/snooping.json](results/snooping.json) under the rules in "
        "[SNOOPING_PROTOCOL.md](SNOOPING_PROTOCOL.md), which were committed before any number "
        "here was computed. The Track L test data had been read for assignments version 2, so "
        "this checks how robust those conclusions are; it changes no assignment.",
        "",
        "## Superior predictive ability: is any model better than the basic rule?",
        "",
        "Hansen's SPA test over every model against the problem's basic rule, stationary "
        "bootstrap, 20,000 resamples. SPA_c is the p-value read; lower and upper (White's "
        "reality check) bracket it. Best model: the largest studentised mean improvement, with "
        "its relative loss difference (negative: more accurate than the basic rule).",
        "",
        "| Problem | Basic rule | Models | Mean block | SPA_c p | lower p | upper p "
        "| Best model | Its difference |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    problems = [p for p in PROBLEMS if p in result["spa"]]
    for problem in problems:
        entry = result["spa"][problem]
        for block in (str(b) for b in sorted(MEAN_BLOCKS)):
            s = entry["spa"][block]
            best = s.get("best_model")
            difference = "-" if best is None else f"{100 * s['best_relative_difference']:+.1f}%"
            lines.append(
                f"| {problem} | `{entry['basic_rule']}` | {s['models_used']} | {block} | "
                f"{_p(s['p_consistent'])} | {_p(s['p_lower'])} | {_p(s['p_upper'])} | "
                f"{'-' if best is None else f'`{best}`'} | {difference} |"
            )
    lines += [
        "",
        "Holm over the three problems, SPA_c at mean block 12: "
        + ", ".join(
            f"{p} {_p(result['spa'][p]['spa_consistent_holm_over_problems'])}" for p in problems
        )
        + ".",
        "",
        "## Block length: do the version 2 conclusions move?",
        "",
        "Moving-block bootstrap with blocks of 6, 12 (the recorded one, reproduced exactly) and "
        "24 months. Champion: against the basic rule, Holm over the seven problems of version 2 "
        "(the exploratory ones keep their recorded p-values). Worse/better: models decided so "
        "against the basic rule, Holm within the problem.",
        "",
        "| Problem | Block | Champion p | Holm p | Decision | Status | Worse than the basic rule "
        "| Better |",
        "|---|---|---|---|---|---|---|---|",
    ]
    blocks = result["block_sensitivity"]
    for problem in problems:
        for block in (str(b) for b in sorted(BLOCKS)):
            entry = blocks[block][problem]
            champion = entry["champion"]
            cells = (
                ["-", "-", "champion is the basic rule", "basic_rule_only"]
                if champion is None
                else [
                    _p(champion["p_value"]),
                    _p(champion["holm_p_over_problems"]),
                    champion["decision"],
                    f"`{champion['status']}`",
                ]
            )
            worse = ", ".join(f"`{m}`" for m in entry["rejected"]) or "none"
            better = ", ".join(f"`{m}`" for m in entry["better"]) or "none"
            lines.append(
                f"| {problem} | {block} | " + " | ".join(cells) + f" | {worse} | {better} |"
            )
    return "\n".join(lines) + "\n"


def main(output: Path = OUTPUT, result: Mapping[str, Any] | None = None) -> int:
    computed = compute() if result is None else result
    (output / "results").mkdir(parents=True, exist_ok=True)
    (output / "results" / "snooping.json").write_text(
        json.dumps(computed, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output / "SNOOPING.md").write_text(render(computed), encoding="utf-8")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
