"""The two stages that touch data: the search, which cannot see the test period, and the evaluation,
which predicts test samples only from settings already written to disk.

`search` is handed `problems.development(...)`, from which every test sample has been removed.
`evaluate` refuses to run unless the search's selection files and the file naming the compared
models exist.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
import traceback
import warnings
from collections.abc import Sequence
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import torch

from prometheus.arena.v2 import econometric, measures, models, problems, sources, training
from prometheus.arena.v2.networks import ABLATIONS, Ablation

ROOT = Path(__file__).resolve().parents[4]
OUTPUT = ROOT / "docs" / "arena_v2"
SELECTION = OUTPUT / "manifests" / "selection"
CHAMPIONS = OUTPUT / "manifests" / "champions.json"
WORK = ROOT / "arena_v2_work"

SAMPLER_SEED = 100
SEEDS = (0, 1, 2, 3, 4)
PATIENCE = 15
TRIALS_A, EPOCHS_A = 15, 60
"""Track A: the first 15 draws of each search (random, so independent of any result), no run longer
than 60 epochs. Track B: all the draws, 150 epochs. Fixed after the timing pilot."""
TRIALS_B, EPOCHS_B = 30, 150


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _versions() -> dict[str, str]:
    names = (
        "torch",
        "numpy",
        "scikit-learn",
        "xgboost-cpu",
        "lightgbm",
        "catboost",
        "statsmodels",
        "arch",
        "optuna",
    )
    return {n: metadata.version(n) for n in names}


def data_digests() -> dict[str, str]:
    path = sources.DATA_DIR / sources.MANIFEST
    return {"panels_manifest": hashlib.sha256(path.read_bytes()).hexdigest()}


def selection_path(problem: str, model: str) -> Path:
    return SELECTION / f"{problem}__{model}.json"


def _quiet() -> None:
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)


class Journal:
    """The finished trials of one search, one JSON line each, so that a stopped search goes on.

    The sampler is seeded and sees only the losses of earlier trials, so the recorded losses make it
    draw the same settings again. A record stands in for a fit only if the settings drawn are those
    it was made with, and the file only if data, versions and limits are the same.
    """

    def __init__(self, path: Path, stamp: dict[str, Any]) -> None:
        self.path = path
        self.stamp: dict[str, Any] = json.loads(json.dumps(stamp))
        records: list[dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8").splitlines() if path.is_file() else []:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:  # the line that the stop cut short
                break
        self.known = records[1:] if records and records[0] == self.stamp else []
        self._rewrite()

    def _rewrite(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        lines = [json.dumps(r) for r in (self.stamp, *self.known)]
        temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
        temporary.replace(self.path)

    def recall(self, number: int, params: dict[str, Any]) -> dict[str, Any] | None:
        if number >= len(self.known):
            return None
        if self.known[number]["params"] != json.loads(json.dumps(params)):
            del self.known[number:]
            self._rewrite()
            return None
        return self.known[number]

    def add(self, record: dict[str, Any]) -> None:
        self.known.append(record)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")


def search(
    problem_name: str,
    name: str,
    *,
    trials: int = TRIALS_B,
    max_epochs: int = EPOCHS_B,
    directory: Path = SELECTION,
    checkpoints: Path | None = None,
) -> dict[str, Any]:
    """Search one model on one problem and write what was chosen."""
    _quiet()
    start = time.perf_counter()
    problem = problems.development(problems.build(problem_name))
    data = problems.scaled(problem)
    base: dict[str, Any] = {
        "problem": problem_name,
        "model": name,
        "family": models.family(name),
        "data": data_digests(),
        "versions": _versions(),
    }
    replayed: list[float] = []

    if models.family(name) == "econometric":
        chosen, forecast, tried = econometric.select(problem, data, name)
        base |= {
            "series_settings": chosen,
            "validation_loss": measures.score(problem, data, problem.validation, forecast),
            "candidates": tried,
        }
    else:
        history: list[dict[str, Any]] = []
        journal = None
        if checkpoints is not None:
            stamp = {k: base[k] for k in ("problem", "model", "data", "versions")}
            stamp |= {"max_epochs": max_epochs, "patience": PATIENCE, "seed": SAMPLER_SEED}
            journal = Journal(checkpoints / f"{problem_name}__{name}.jsonl", stamp)

        def attempt(number: int, params: dict[str, Any]) -> dict[str, Any]:
            record: dict[str, Any] = {"number": number, "params": params}
            began = time.perf_counter()
            try:
                outcome = models.fit(
                    problem,
                    data,
                    name,
                    params,
                    seed=SAMPLER_SEED,
                    max_epochs=max_epochs,
                    patience=PATIENCE,
                )
                forecast = outcome.predict(problem.validation)
                loss = measures.score(problem, data, problem.validation, forecast)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError, RuntimeError) as error:
                record["error"] = f"{type(error).__name__}: {error}"[:300]
                return record
            finally:
                record["seconds"] = round(time.perf_counter() - began, 3)
            if not math.isfinite(loss):
                record["error"] = "non-finite validation loss"
                return record
            record["validation_loss"] = loss
            record["parameters"] = outcome.parameters
            record["validation_loss_a"] = loss
            if outcome.run is not None:
                record |= {
                    "best_epoch": outcome.run.best_epoch,
                    "epochs": outcome.run.epochs,
                    "stop": outcome.run.stop,
                }
                # what a limit of EPOCHS_A would have kept: the same run, cut there
                record["validation_loss_a"] = min(
                    (
                        h["validation_loss"]
                        for h in outcome.run.history[:EPOCHS_A]
                        if math.isfinite(h["validation_loss"])
                    ),
                    default=math.inf,
                )
            return record

        def objective(trial: optuna.Trial) -> float:
            params = models.space(trial, problem, name)
            record = journal.recall(trial.number, params) if journal else None
            if record is None:
                record = attempt(trial.number, params)
                if journal:
                    journal.add(record)
            else:
                replayed.append(record["seconds"])
            history.append(record)
            return float(record.get("validation_loss", math.inf))

        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=SAMPLER_SEED, n_startup_trials=TRIALS_A),
        )
        study.optimize(objective, n_trials=trials)
        usable = [r for r in history if "validation_loss" in r]
        if not usable:
            raise ValueError(f"{problem_name}/{name}: every trial failed")
        best = min(usable, key=lambda r: r["validation_loss"])
        equal = [r for r in usable if r["number"] < TRIALS_A]
        best_a = min(equal or usable, key=lambda r: r["validation_loss_a"])
        base |= {
            "trials": history,
            "max_epochs": max_epochs,
            "patience": PATIENCE,
            "search_seed": SAMPLER_SEED,
            "validation_loss": best["validation_loss"],
            "B": {
                "trial": best["number"],
                "params": best["params"],
                "validation_loss": best["validation_loss"],
                "max_epochs": max_epochs,
            },
            "A": {
                "trial": best_a["number"],
                "params": best_a["params"],
                "validation_loss": best_a["validation_loss_a"],
                "max_epochs": EPOCHS_A,
            },
        }
    # trials taken from the journal cost what they cost when they were fitted
    base["seconds"] = round(time.perf_counter() - start + sum(replayed), 2)
    base["replayed_trials"] = len(replayed)
    _write(directory / f"{problem_name}__{name}.json", base)
    return base


def read_selection(problem: str, name: str, directory: Path = SELECTION) -> dict[str, Any]:
    path = directory / f"{problem}__{name}.json"
    if not path.is_file():
        raise ValueError(f"no selection was written for {problem}/{name}: test stays unread")
    value: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return value


def _lowest(table: dict[str, float], family: dict[str, str], kinds: tuple[str, ...]) -> str:
    return min((n for n in table if family[n] in kinds), key=lambda n: table[n])


def champions(names: Sequence[str]) -> dict[str, Any]:
    """Name C, D and H of each problem from validation losses alone, and write them."""
    out: dict[str, Any] = {}
    for problem_name in names:
        problem = problems.development(problems.build(problem_name))
        data = problems.scaled(problem)
        table: dict[str, float] = {
            rule: measures.score(problem, data, problem.validation, forecast[problem.validation])
            for rule, forecast in problem.basic.items()
        }
        family: dict[str, str] = {rule: "basic" for rule in table}
        expected = (*econometric.models_for(problem), *models.searched_models(problem))
        for name in expected:
            table[name] = float(read_selection(problem_name, name)["validation_loss"])
            family[name] = models.family(name)

        hybrid = _lowest(table, family, ("hybrid",))
        out[problem_name] = {
            "C": _lowest(table, family, ("basic", "econometric", "ml")),
            "D": _lowest(table, family, ("deep",)),
            "H": hybrid,
            "K": f"{hybrid}:classical",
            "validation_losses": table,
        }
    existing = json.loads(CHAMPIONS.read_text("utf-8")) if CHAMPIONS.is_file() else {}
    _write(CHAMPIONS, existing | out)
    return out


def evaluate(
    problem_name: str,
    name: str,
    *,
    work: Path = WORK,
    selection_dir: Path = SELECTION,
    tracks: Sequence[str] | None = None,
    ablation_set: Sequence[Ablation] | None = None,
) -> Path:
    """Refit the chosen settings on the training period and predict validation and test.

    The defaults are track A and B read from `SELECTION`, with every ablation of a hybrid. Track L
    names another directory of selection files, track B alone, and the two ablations it needs."""
    _quiet()
    if not CHAMPIONS.is_file() or problem_name not in json.loads(CHAMPIONS.read_text("utf-8")):
        raise ValueError(f"{problem_name}: the compared models are not named yet")
    problem = problems.build(problem_name)
    data = problems.scaled(problem)
    arrays: dict[str, np.ndarray] = {}
    report: dict[str, Any] = {"problem": problem_name, "model": name, "runs": {}}

    def keep(label: str, forecast_of: Any, extra: dict[str, Any]) -> None:
        began = time.perf_counter()
        arrays[f"test|{label}"] = forecast_of(problem.test)
        latency = time.perf_counter() - began
        arrays[f"validation|{label}"] = forecast_of(problem.validation)
        report["runs"][label] = extra | {
            "inference_seconds_per_sample": latency / len(problem.test)
        }

    family = models.family(name)
    if family == "basic":
        keep(f"{name}|B|0", lambda rows: problem.basic[name][rows], {"parameters": 0})
    elif family == "econometric":
        selection = read_selection(problem_name, name, selection_dir)
        began = time.perf_counter()
        full = np.full(len(problem.target), np.nan)
        for s, config in enumerate(selection["series_settings"]):
            rows = np.sort(
                np.concatenate(
                    [
                        problem.validation[problem.series[problem.validation] == s],
                        problem.test[problem.series[problem.test] == s],
                    ]
                )
            )
            full[rows] = econometric.forecast(problem, data, name, config, s, rows)
        keep(f"{name}|B|0", lambda rows: full[rows], {"fit_seconds": time.perf_counter() - began})
    else:
        selection = read_selection(problem_name, name, selection_dir)
        kept = ["B"] if tracks is None else list(tracks)
        if tracks is None and (selection["A"]["params"], selection["A"]["max_epochs"]) != (
            selection["B"]["params"],
            selection["B"]["max_epochs"],
        ):
            kept.append("A")
        ablations: tuple[Ablation, ...] = ("trainable",)
        if ablation_set is not None:
            ablations = tuple(ablation_set)
        elif family == "hybrid":
            ablations = ABLATIONS
        for track in kept:
            chosen = selection[track]
            for ablation in ablations if track == "B" else ablations[:1]:
                label = name if ablation == "trainable" else f"{name}:{ablation}"
                for seed in SEEDS if _stochastic(name) else SEEDS[:1]:
                    began = time.perf_counter()
                    outcome = models.fit(
                        problem,
                        data,
                        name,
                        chosen["params"],
                        seed=seed,
                        max_epochs=chosen["max_epochs"],
                        patience=PATIENCE,
                        ablation=ablation,
                    )
                    extra: dict[str, Any] = {
                        "parameters": outcome.parameters,
                        "fit_seconds": time.perf_counter() - began,
                    }
                    if outcome.run is not None:
                        extra |= outcome.run.record() | {"history": outcome.run.history}
                        split = _split(problem, data, name, chosen["params"])
                        if split is not None:
                            extra["diagnostics"] = training.diagnostics(
                                outcome.run.model,
                                split,
                                classification=problem.kind == "classification",
                            )
                    keep(f"{label}|{track}|{seed}", outcome.predict, extra)
                    if outcome.spread is not None:
                        arrays[f"sigma|{label}|{track}|{seed}"] = outcome.spread(problem.test)
    # the peak of this process, which runs one job
    report["peak_memory_mb"] = _peak_memory_mb()
    target = work / "evaluation" / f"{problem_name}__{name}"
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target.with_suffix(".npz"), **arrays)  # type: ignore[arg-type]
    _write(target.with_suffix(".json"), report)
    return target.with_suffix(".npz")


def run_job(stage: str, problem: str, model: str, trials: int, epochs: int) -> tuple[float, str]:
    """One job in its own process: (seconds, the error if it failed). It lives here because a
    spawned process cannot import a function from the package's `__main__`."""
    torch.set_num_threads(1)
    start = time.perf_counter()
    try:
        if stage == "search":
            search(problem, model, trials=trials, max_epochs=epochs, checkpoints=WORK / "search")
        else:
            evaluate(problem, model)
    except Exception:  # a failed job is reported and the rest go on
        return time.perf_counter() - start, traceback.format_exc(limit=8)
    return time.perf_counter() - start, ""


def _peak_memory_mb() -> float | None:
    """Peak resident memory of this process (Linux: kilobytes), where the system reports it."""
    try:
        import resource
    except ImportError:  # Windows has no `resource`
        return None
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _split(
    problem: problems.Problem, data: problems.Scaled, name: str, params: dict[str, Any]
) -> training.Split | None:
    """The validation samples as a network over the raw window reads them."""
    if name in models.QUANTUM or name in models.COMPRESSED:
        return None
    return training.take(problem, data, problem.validation, int(params["lookback"]))


def _stochastic(name: str) -> bool:
    deterministic = {"ridge", "lasso", "elastic_net", "ridge_pc4"}
    return name not in deterministic
