"""The track T runner: every panel's searches as one plan, run by a pool of at most 12 workers.

Protocol: docs/model_selection/PROTOCOL_PANELS.md, sections 3 and 8. The plan is made from the
recorded panel manifests (no data value is read to make it). Each job rebuilds its panel, checks
the panel's fingerprint against the manifest, removes the test part (`problems.development`), and
searches on the validation part only, so no job can read a test target.

Jobs, by panel kind:

- window panels: a reference job (the basic rules and the theory models of section 8.2, scored
  by the arena's loss), logit and probit for a classification, and the arena's searched models
  (`models.searched_models`) with the arena's search, journalled per trial like the arena's;
- T13 (count): the reference job, the count models (`countmodels`), the networks with a Poisson
  loss (`deeptargets`);
- T16 (quantile): the quantile models (`quantilemodels`), the networks with a pinball loss, one
  job per level;
- T15 (text): the text models (`textmodels`), one job per model.

The arena's univariate time-series models (AR, ARIMA, ETS) read `Problem.values`, which the
panels do not fill; they are not in the plan, and the theory models stand where a panel has one.
T17 is an evaluation of N2 and N3 forecasts, not a search, so it is not in the plan either.

Jobs run lightest panel first and, within a panel, cheapest family first. A finished job leaves a
result file and is skipped by a later run; an arena search goes on from its journal. The runner
refuses to start while the track L search has unfinished jobs.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import math
import os
import time
import traceback
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from prometheus.arena.v2 import networks, study
from prometheus.selection import monitor
from prometheus.selection.panels import core

WORK = study.WORK / "track_t"
RESULTS = WORK / "selection"
JOURNALS = WORK / "journals"
PLAN = WORK / "plan.json"
MAX_WORKERS = 12
NICE = 10
TRIALS = 30
EPOCHS = 150
_THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")

ORDER = {
    "reference": 0,
    "econometric": 1,
    "regime": 1,
    "univariate": 1,
    "count": 1,
    "quantile": 1,
    "text": 2,
    "ml": 2,
    "compressed": 3,
    "deep": 4,
    "deep_count": 4,
    "deep_quantile": 4,
    "hybrid": 5,
    "quantum": 6,
}
"""Cheapest family first within a panel."""
LEFT_OUT = {
    "T17": "an evaluation of N2 and N3 forecasts through the allocation rule, not a search",
}
TEXT_PANEL, COUNT_PANEL, QUANTILE_PANEL = "T15", "T13", "T16"


class TrackLRunning(RuntimeError):
    pass


def key(job: Mapping[str, Any]) -> str:
    level = job.get("level")
    suffix = "" if level is None else f"_q{round(100 * float(level)):02d}"
    return f"{job['panel']}__{job['kind']}__{job['model']}{suffix}"


def _family(model: str) -> str:
    from prometheus.arena.v2 import models

    return str(models.family(model))


def _searched(target_channel: int | None) -> tuple[str, ...]:
    """`models.searched_models`, from the manifest's target channel instead of a built problem."""
    from prometheus.arena.v2 import classical, models

    deep = tuple(
        n
        for n in networks.DEEP
        if target_channel is not None or n not in networks.NEEDS_TARGET_HISTORY
    )
    return (*classical.MODELS, *deep, *networks.HYBRIDS, *models.QUANTUM, *models.COMPRESSED)


def _deep_targets(target_channel: int | None) -> tuple[str, ...]:
    from prometheus.selection import deeptargets

    deep = tuple(
        n
        for n in networks.DEEP
        if n not in deeptargets.LEFT_OUT
        and (target_channel is not None or n not in networks.NEEDS_TARGET_HISTORY)
    )
    return (*deep, *networks.HYBRIDS)


def jobs_for(entry: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The jobs of one panel, from its manifest."""
    from prometheus.selection import countmodels, quantilemodels, regimejobs, textmodels, tsjobs

    panel = str(entry["panel"])
    samples = entry["samples"]
    size = float(samples["train"] + samples["validation"])
    if panel == TEXT_PANEL:
        weight = size * textmodels.MAX_TOKENS
        return [
            {"panel": panel, "kind": "text", "model": m, "weight": weight}
            for m in textmodels.MODELS
        ]
    target_channel = entry.get("target_channel")
    weight = size * float(entry["window_periods"]) * max(1, len(entry["channels"]))
    base = {"panel": panel, "weight": weight}
    if panel == QUANTILE_PANEL:
        return [{**base, "kind": "quantile", "model": m} for m in quantilemodels.MODELS] + [
            {**base, "kind": "deep_quantile", "model": m, "level": level}
            for m in _deep_targets(target_channel)
            for level in quantilemodels.LEVELS
        ]
    jobs = [{**base, "kind": "reference", "model": "basic_and_theory"}]
    if panel == COUNT_PANEL:
        jobs += [{**base, "kind": "count", "model": m} for m in countmodels.MODELS]
        jobs += [{**base, "kind": "deep_count", "model": m} for m in _deep_targets(target_channel)]
        return jobs
    if entry.get("kind") == "classification":
        jobs += [{**base, "kind": "econometric", "model": m} for m in ("logit", "probit")]
    if tsjobs.applies(entry):  # section 3: AR, ARIMA, ETS
        jobs += [
            {**base, "kind": "univariate", "model": m, "frequency": str(entry["frequency"])}
            for m in tsjobs.MODELS
        ]
    if regimejobs.applies(entry):  # PROTOCOL_ATLAS 10.3 and 10.8
        frequency = str(entry["frequency"])
        jobs += [
            {**base, "kind": "regime", "model": m, "frequency": frequency}
            for m in regimejobs.MODELS
        ]
    jobs += [{**base, "kind": _family(m), "model": m} for m in _searched(target_channel)]
    return jobs


def plan(manifests: Path | None = None) -> dict[str, Any]:
    folder = core.PANEL_MANIFESTS if manifests is None else manifests
    entries = [json.loads(p.read_text("utf-8")) for p in sorted(folder.glob("*.json"))]
    jobs: list[dict[str, Any]] = []
    for entry in entries:
        if entry["panel"] not in LEFT_OUT:
            jobs += jobs_for(entry)
    jobs.sort(key=lambda j: (j["weight"], j["panel"], ORDER[j["kind"]], j["model"]))
    for job in jobs:
        job["trials"] = TRIALS
        job["key"] = key(job)
    return {
        "protocol": core.PROTOCOL,
        "ordered_by": "panel weight (training and validation samples x window x channels; "
        "samples x tokens for text), then family; no data value was read",
        "trials": TRIALS,
        "max_epochs": EPOCHS,
        "max_workers": MAX_WORKERS,
        "left_out": {
            **LEFT_OUT,
            "garch family for T05": "the panel holds monthly realised volatility, not daily "
            "returns (Problem.daily is empty); the HAR theory model is its volatility model",
        },
        "jobs": jobs,
    }


# --- one job ------------------------------------------------------------------------------------


@functools.cache
def load(panel: str) -> Any:
    """The panel as built from the raw files, its fingerprint checked against its manifest."""
    from prometheus.arena.v2 import problems
    from prometheus.selection import panels
    from prometheus.selection.panels import risk, text

    recorded = json.loads((core.PANEL_MANIFESTS / f"{panel}.json").read_text("utf-8"))
    built: Any
    if panel == TEXT_PANEL:
        built = text.build_t15()
        found = text.fingerprint(built)
    elif panel == QUANTILE_PANEL:
        problem, split, _ = risk.build_t16()
        found = str(risk.manifest(problem, split)["fingerprint_sha256"])
        built = problems.development(problem)
    else:
        problem = panels.build(panel)[0].problem
        found = core.fingerprint(problem)
        built = problems.development(problem)
    if found != recorded["fingerprint_sha256"]:
        raise core.DataError(f"{panel}: the panel built now differs from its manifest")
    return built


def _arena_search(
    panel: str, problem: Any, name: str, trials: int, max_epochs: int, journals: Path
) -> dict[str, Any]:
    """`study.search` on a panel's problem: the same sampler, limits, journal and record."""
    import optuna

    from prometheus.arena.v2 import measures, models, problems

    study._quiet()
    data = problems.scaled(problem)
    stamp = {
        "panel": panel,
        "model": name,
        "fingerprint": core.fingerprint(problem),
        "versions": study._versions(),
        "max_epochs": max_epochs,
        "patience": study.PATIENCE,
        "seed": study.SAMPLER_SEED,
    }
    journal = study.Journal(journals / f"{panel}__{name}.jsonl", stamp)
    history: list[dict[str, Any]] = []

    def attempt(number: int, params: dict[str, Any]) -> dict[str, Any]:
        record: dict[str, Any] = {"number": number, "params": params}
        began = time.perf_counter()
        try:
            outcome = models.fit(
                problem,
                data,
                name,
                params,
                seed=study.SAMPLER_SEED,
                max_epochs=max_epochs,
                patience=study.PATIENCE,
            )
            loss = measures.score(
                problem, data, problem.validation, outcome.predict(problem.validation)
            )
        except (ValueError, FloatingPointError, np.linalg.LinAlgError, RuntimeError) as error:
            record["error"] = f"{type(error).__name__}: {error}"[:300]
            return record
        finally:
            record["seconds"] = round(time.perf_counter() - began, 3)
        if not math.isfinite(loss):
            record["error"] = "non-finite validation loss"
            return record
        record |= {"validation_loss": loss, "parameters": outcome.parameters}
        if outcome.run is not None:
            record |= {
                "best_epoch": outcome.run.best_epoch,
                "epochs": outcome.run.epochs,
                "stop": outcome.run.stop,
            }
        return record

    def objective(trial: optuna.Trial) -> float:
        params = models.space(trial, problem, name)
        record = journal.recall(trial.number, params)
        if record is None:
            record = attempt(trial.number, params)
            journal.add(record)
        history.append(record)
        return float(record.get("validation_loss", math.inf))

    sampler = optuna.samplers.TPESampler(seed=study.SAMPLER_SEED, n_startup_trials=study.TRIALS_A)
    optuna.create_study(direction="minimize", sampler=sampler).optimize(objective, n_trials=trials)
    usable = [r for r in history if "validation_loss" in r]
    if not usable:
        raise ValueError(f"{panel}/{name}: every trial failed")
    best = min(usable, key=lambda r: r["validation_loss"])
    return {
        "validation_loss": best["validation_loss"],
        "best": {"trial": best["number"], "params": best["params"]},
        "trials": history,
        "search_seed": study.SAMPLER_SEED,
    }


def _reference(panel: str, problem: Any) -> dict[str, Any]:
    """Basic rules and theory models on validation, scored by the arena's loss (and the theory
    module's own, for the record)."""
    from prometheus.arena.v2 import measures, problems
    from prometheus.selection import theorymodels

    data = problems.scaled(problem)
    rows = problem.validation
    losses = {
        f"basic:{name}": measures.score(problem, data, rows, forecast[rows])
        for name, forecast in problem.basic.items()
    }
    theory: dict[str, Any] = {}
    for spec in theorymodels.specs(panel):
        fitted = theorymodels.fit(problem, spec)
        losses[f"theory:{spec.name}"] = measures.score(problem, data, rows, fitted.predict(rows))
        theory[spec.name] = {
            "own_loss": fitted.validation_loss,
            "coefficients": fitted.coefficients,
        }
    best = min(losses, key=losses.__getitem__)
    return {"validation_loss": losses[best], "best": best, "losses": losses, "theory": theory}


def execute(job: Mapping[str, Any], *, journals: Path = JOURNALS) -> dict[str, Any]:
    """Run one job in this process and return its record (no test target is read)."""
    from prometheus.arena.v2 import econometric, measures, problems
    from prometheus.selection import (
        countmodels,
        deeptargets,
        quantilemodels,
        regimejobs,
        textmodels,
        tsjobs,
    )

    panel, kind, model = str(job["panel"]), str(job["kind"]), str(job["model"])
    trials = int(job.get("trials", TRIALS))
    epochs = int(job.get("max_epochs", EPOCHS))
    built = load(panel)
    if kind == "reference":
        return _reference(panel, built)
    if kind == "econometric":
        data = problems.scaled(built)
        chosen, forecast, tried = econometric.select(built, data, model)
        loss = measures.score(built, data, built.validation, forecast)
        return {"validation_loss": loss, "best": chosen, "trials": tried}
    if kind == "regime":
        return regimejobs.run(built, model, str(job["frequency"]), trials)
    if kind == "univariate":
        return tsjobs.run(built, model, str(job["frequency"]))
    if kind in ("count", "quantile"):
        module: Any = countmodels if kind == "count" else quantilemodels
        if model.startswith("lightgbm"):
            return dict(module.search(built, trials=trials))
        fitted = module.fit(built, model)
        return {"validation_loss": fitted.validation_loss, "record": fitted.record}
    if kind in ("deep_count", "deep_quantile"):
        target: deeptargets.Target = "count" if kind == "deep_count" else "quantile"
        return deeptargets.search(
            built, model, target=target, level=job.get("level"), trials=trials, max_epochs=epochs
        )
    if kind == "text":
        return dataclasses.asdict(textmodels.search(built, model, trials=trials, max_epochs=epochs))
    return _arena_search(panel, built, model, trials, epochs, journals)


def _plain(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    return str(value)


def run_job(job: Mapping[str, Any], results: Path = RESULTS, journals: Path = JOURNALS) -> str:
    """One job in a worker: writes its result (or its error) and returns the error, if any."""
    import torch

    torch.set_num_threads(1)
    results.mkdir(parents=True, exist_ok=True)
    name = key(job)
    started = results / f"{name}.started"
    started.write_text(f"{time.time():.0f} {os.getpid()}\n", encoding="utf-8")
    began = time.perf_counter()
    try:
        record = execute(job, journals=journals)
    except Exception:  # a failed job is reported and the others go on
        error = traceback.format_exc(limit=8)
        (results / f"{name}.error.txt").write_text(error, encoding="utf-8")
        return error
    finally:
        started.unlink(missing_ok=True)
    out = {
        "job": dict(job),
        "seconds": round(time.perf_counter() - began, 2),
        "note": "validation only; the test part was removed before the search",
        **record,
    }
    temporary = results / f"{name}.tmp"
    temporary.write_text(json.dumps(out, indent=1, default=_plain) + "\n", encoding="utf-8")
    temporary.replace(results / f"{name}.json")
    (results / f"{name}.error.txt").unlink(missing_ok=True)
    return ""


def _worker() -> None:  # pragma: no cover - runs in the spawned workers
    os.nice(NICE)


# --- status and the command line ----------------------------------------------------------------


def state(job: Mapping[str, Any], results: Path, journals: Path, now: float) -> str:
    name = key(job)
    if (results / f"{name}.json").is_file():
        return "finished"
    if (results / f"{name}.error.txt").is_file():
        return "failed"
    marker = results / f"{name}.started"
    journal = journals / f"{job['panel']}__{job['model']}.jsonl"
    latest = max(
        (p.stat().st_mtime for p in (marker, journal) if p.is_file()),
        default=None,
    )
    if marker.is_file() and latest is not None:
        return "stale" if now - latest > monitor.STALE_SECONDS else "running"
    return "pending"


def status(
    made: Mapping[str, Any],
    results: Path = RESULTS,
    journals: Path = JOURNALS,
    now: float | None = None,
) -> dict[str, Any]:
    moment = time.time() if now is None else now
    jobs: Sequence[Mapping[str, Any]] = made["jobs"]
    states = [state(j, results, journals, moment) for j in jobs]
    names = ("finished", "running", "stale", "failed", "pending")
    panels: dict[str, dict[str, int]] = {}
    for job, s in zip(jobs, states, strict=True):
        counts = panels.setdefault(str(job["panel"]), dict.fromkeys(names, 0))
        counts[s] += 1
    return {
        "jobs": len(jobs),
        **{n: states.count(n) for n in names},
        "trials_journalled": sum(monitor.journal_trials(p) for p in journals.glob("*.jsonl")),
        "panels": panels,
        "resources": monitor.resources(results),
    }


def track_l_unfinished() -> int:
    """Jobs of the track L plan without a selection file (0 when there is no plan)."""
    from prometheus.arena.v2 import large

    if not large.PLAN.is_file():
        return 0
    made = json.loads(large.PLAN.read_text("utf-8"))
    return sum(
        not (large.directory_of(j["stage"]) / f"{j['problem']}__{j['model']}.json").is_file()
        for j in made["jobs"]
    )


def pending(made: Mapping[str, Any], panels: Sequence[str] | None, results: Path) -> list[Any]:
    return [
        j
        for j in made["jobs"]
        if (not panels or j["panel"] in panels) and not (results / f"{key(j)}.json").is_file()
    ]


def run(
    made: Mapping[str, Any],
    *,
    workers: int,
    panels: Sequence[str] | None = None,
    results: Path = RESULTS,
    journals: Path = JOURNALS,
) -> int:
    if workers < 1 or workers > MAX_WORKERS:
        raise ValueError(f"workers must be 1..{MAX_WORKERS} (the protocol's limit)")
    unfinished = track_l_unfinished()
    if unfinished:
        raise TrackLRunning(f"track L has {unfinished} unfinished jobs; track T waits for it")
    for variable in _THREADS:
        os.environ[variable] = "1"
    jobs = pending(made, panels, results)
    print(f"{len(jobs)} jobs, {workers} workers, nice {NICE}", flush=True)
    failures = 0
    context = get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=context, initializer=_worker) as pool:
        futures = {pool.submit(run_job, j, results, journals): j for j in jobs}
        for count, future in enumerate(as_completed(futures), start=1):
            error = future.result()
            failures += bool(error)
            verdict = "FAILED" if error else "done"
            print(f"[{count}/{len(jobs)}] {futures[future]['key']} {verdict}", flush=True)
    return 1 if failures else 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m prometheus.selection.trackt")
    parser.add_argument("stage", choices=("plan", "run", "status"))
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    parser.add_argument("--panels", nargs="+", help="only these panels")
    args = parser.parse_args(argv)
    if args.stage == "plan":
        made = plan()
        PLAN.parent.mkdir(parents=True, exist_ok=True)
        PLAN.write_text(json.dumps(made, indent=1) + "\n", encoding="utf-8")
        counts: dict[str, int] = {}
        for job in made["jobs"]:
            counts[job["panel"]] = counts.get(job["panel"], 0) + 1
        print(f"{len(made['jobs'])} jobs: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
        print("written", PLAN)
        return 0
    if not PLAN.is_file():
        raise SystemExit("no plan: run `plan` first")
    made = json.loads(PLAN.read_text("utf-8"))
    if args.stage == "status":
        print(json.dumps(status(made, RESULTS, JOURNALS), indent=1))
        return 0
    try:
        return run(
            made, workers=args.workers, panels=args.panels, results=RESULTS, journals=JOURNALS
        )
    except (TrackLRunning, ValueError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
