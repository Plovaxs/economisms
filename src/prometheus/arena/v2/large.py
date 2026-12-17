"""Track L (protocol section 9): the track B searches carried on to 300 draws; cheap ones to 3,000.

Nothing here reads a test sample. The plan names models from validation losses and from measured
search times; the search is `study.search` with more draws. The sampler is seeded and sees only
earlier losses, so the first 30 draws of a longer search are the 30 draws of track B. The track B
journal is copied in and its trials are replayed rather than fitted again, and
`prefix_matches_track_b` records that the replay found the same best setting.

Run it with `python -m prometheus.arena.v2.large_cli plan` and then `... large_cli search`. The
search stage lives in this module, not in the entry point, because a spawned process cannot import
a function from `__main__`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
import traceback
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import torch

from prometheus.arena.v2 import models, problems, study

TRIALS_L = 300
TRIALS_CHEAP = 3000
EPOCHS_L = study.EPOCHS_B
CURVE = (30, 100, 300, 1000, 3000)
"""The numbers of draws at which every model's chosen setting is scored (protocol section 9)."""
DEEP_KEPT = 4
"""Stage 1: the deep model named D and the three that follow it on track B validation loss."""

MANIFESTS = study.OUTPUT / "manifests"
PLAN = MANIFESTS / "large_plan.json"
SELECTION_L = MANIFESTS / "selection_large"
SELECTION_L3000 = MANIFESTS / "selection_large_3000"
CHECKPOINTS = study.WORK / "search_large"
WORK_L = study.WORK / "large"

_THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
_STAGES = {
    0: "cheap models, 300 draws",
    1: "leading deep models and the hybrid H, 300 draws",
    2: "every other deep, hybrid and quantum model, 300 draws",
    3: "cheap models, 300 to 3,000 draws",
}


def directory_of(stage: int) -> Path:
    return SELECTION_L3000 if stage == 3 else SELECTION_L


def plan() -> dict[str, Any]:
    """The jobs of track L in the order they run, from track B selection files and the champions."""
    champions = json.loads(study.CHAMPIONS.read_text("utf-8"))
    jobs: list[dict[str, Any]] = []
    for panel in problems.PANELS:
        problem = problems.development(problems.build(panel))
        losses: dict[str, float] = champions[panel]["validation_losses"]
        seconds = {
            name: float(study.read_selection(panel, name)["seconds"])
            for name in models.searched_models(problem)
        }
        deep = sorted((n for n in seconds if models.family(n) == "deep"), key=lambda n: losses[n])[
            :DEEP_KEPT
        ]
        leading = {*deep, champions[panel]["H"]}
        for name, took in seconds.items():
            family = models.family(name)
            if family in ("ml", "compressed"):
                stage = 0
            elif name in leading:
                stage = 1
            else:
                stage = 2
            jobs.append(
                {
                    "stage": stage,
                    "problem": panel,
                    "model": name,
                    "family": family,
                    "trials": TRIALS_L,
                    "track_b_seconds": round(took, 1),
                }
            )
            if family == "ml":
                jobs.append(
                    {
                        "stage": 3,
                        "problem": panel,
                        "model": name,
                        "family": family,
                        "trials": TRIALS_CHEAP,
                        "track_b_seconds": round(took, 1),
                    }
                )
    # by stage, then the longest first, so that the long searches do not end up last
    jobs.sort(key=lambda j: (j["stage"], -j["track_b_seconds"], j["problem"], j["model"]))
    return {
        "stages": {str(k): v for k, v in _STAGES.items()},
        "ranked_by": "track B validation losses in manifests/champions.json; order by measured "
        "track B search seconds; no test result was read",
        "epochs": EPOCHS_L,
        "jobs": jobs,
    }


def _carry_over(problem: str, model: str) -> None:
    """Start the track L journal from the track B one: the same draws, already fitted."""
    source = study.WORK / "search" / f"{problem}__{model}.jsonl"
    target = CHECKPOINTS / f"{problem}__{model}.jsonl"
    if source.is_file() and not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def curve_points(trials: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """For each number of draws, the best setting among the first that many, by validation loss."""
    points: list[dict[str, Any]] = []
    for n in CURVE:
        if n > len(trials):
            break
        usable = [t for t in trials[:n] if "validation_loss" in t]
        if not usable:
            continue
        best = min(usable, key=lambda t: t["validation_loss"])
        points.append(
            {
                "draws": n,
                "trial": best["number"],
                "params": best["params"],
                "validation_loss": best["validation_loss"],
            }
        )
    return points


def compact(selection: dict[str, Any], reference: dict[str, Any] | None) -> dict[str, Any]:
    """The selection file without its per-trial records: the losses, the times, the curve."""
    trials: list[dict[str, Any]] = selection.pop("trials", [])
    curve = curve_points(trials)
    selection["trial_validation_losses"] = [t.get("validation_loss") for t in trials]
    selection["trial_seconds"] = [t.get("seconds") for t in trials]
    selection["failed_trials"] = sum("error" in t for t in trials)
    selection["curve"] = curve
    if reference is not None and curve:
        first = curve[0] if curve[0]["draws"] == study.TRIALS_B else None
        selection["prefix_matches_track_b"] = bool(
            first is not None
            and first["params"] == reference["B"]["params"]
            and first["validation_loss"] == reference["B"]["validation_loss"]
        )
    return selection


def run_job(problem: str, model: str, trials: int, stage: int) -> tuple[float, str]:
    """One job in its own process: (seconds, the error if it failed)."""
    torch.set_num_threads(1)
    start = time.perf_counter()
    try:
        _carry_over(problem, model)
        directory = directory_of(stage)
        done = study.search(
            problem,
            model,
            trials=trials,
            max_epochs=EPOCHS_L,
            directory=directory,
            checkpoints=CHECKPOINTS,
        )
        reference = study.read_selection(problem, model)
        path = directory / f"{problem}__{model}.json"
        path.write_text(
            json.dumps(compact(done, reference), indent=1, sort_keys=True) + "\n", encoding="utf-8"
        )
    except Exception:  # a failed job is reported and the rest go on
        return time.perf_counter() - start, traceback.format_exc(limit=8)
    return time.perf_counter() - start, ""


def pending(stages: Sequence[int] | None = None) -> list[dict[str, Any]]:
    """The jobs of the plan whose selection file is not written yet, in plan order."""
    if not PLAN.is_file():
        raise SystemExit("no plan: run `plan` first (it is part of the protocol, section 9)")
    jobs: list[dict[str, Any]] = json.loads(PLAN.read_text("utf-8"))["jobs"]
    return [
        j
        for j in jobs
        if (stages is None or j["stage"] in stages)
        and not (directory_of(j["stage"]) / f"{j['problem']}__{j['model']}.json").is_file()
    ]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m prometheus.arena.v2.large_cli")
    parser.add_argument("stage", choices=("plan", "search"))
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--stages", type=int, nargs="+", choices=sorted(_STAGES))
    arguments = parser.parse_args(argv)
    for variable in _THREADS:
        os.environ[variable] = "1"
    if arguments.stage == "plan":
        made = plan()
        PLAN.write_text(json.dumps(made, indent=1) + "\n", encoding="utf-8")
        for stage, label in _STAGES.items():
            wanted = [j for j in made["jobs"] if j["stage"] == stage]
            hours = sum(j["track_b_seconds"] for j in wanted) / 3600
            print(f"stage {stage}: {len(wanted):3d} jobs ({label}); track B seconds {hours:.1f} h")
        print("written", PLAN)
        return 0
    jobs = pending(arguments.stages)
    print(f"{len(jobs)} jobs, {arguments.workers} workers", flush=True)
    failures = 0
    with ProcessPoolExecutor(arguments.workers, mp_context=get_context("spawn")) as pool:
        futures = {
            pool.submit(run_job, j["problem"], j["model"], j["trials"], j["stage"]): j for j in jobs
        }
        for count, future in enumerate(as_completed(futures), start=1):
            job = futures[future]
            seconds, error = future.result()
            failures += bool(error)
            status = "FAILED" if error else "done"
            print(
                f"[{count}/{len(jobs)}] stage {job['stage']} {job['problem']} {job['model']} "
                f"{job['trials']} {status} {seconds:.0f}s",
                flush=True,
            )
            if error:
                print(error, flush=True)
    return 1 if failures else 0
