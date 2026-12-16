"""The two secondary experiments of protocol section 6, run after the models are named.

- **Walk-forward:** C, D, H and K refitted at the start of every test year on everything before it,
  with the settings the search chose. Models that stop early keep the last 24 months to stop on;
  the others learn from them too.
- **Size:** global models of the inflation panel trained on 1, 3, 6, 12 and all 18 countries. The
  sets are runs of neighbours in the panel's order, started once at every country, and each model is
  scored on the test months of the country its set starts with, so every size is scored on the same
  18 series.

`python -m prometheus.arena.v2.extensions` writes `results/walk_forward.json` and
`results/size_experiment.json`.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from typing import Any

import numpy as np
import torch

from prometheus.arena.v2 import econometric, measures, models, problems, statistics, study

SEEDS = (0, 1, 2)
STOPPING_MONTHS = 24
SIZES = (1, 3, 6, 12, 18)
EARLY_STOPPING = frozenset({"xgboost", "lightgbm", "catboost"})


def _stops_early(name: str) -> bool:
    return models.is_network(name) or name in EARLY_STOPPING


def year_problem(problem: problems.Problem, year: int, *, hold_out: bool) -> problems.Problem:
    """The problem as it stands on 1 January of `year`: that year's samples are the ones to
    predict, everything before them is for learning."""
    start = np.datetime64(f"{year}-01", "M")
    end = np.datetime64(f"{year + 1}-01", "M")
    month = problem.target_month
    last = np.datetime64("2026-09", "M")
    past = np.flatnonzero(month < start)
    held = start - np.timedelta64(STOPPING_MONTHS, "M")
    train = past[month[past] < held] if hold_out else past
    validation = past[month[past] >= held]
    test = np.flatnonzero((month >= start) & (month < end) & (month <= last))
    return replace(problem, train=train, validation=validation, test=test)


def _forecast(
    problem: problems.Problem, data: problems.Scaled, name: str, ablation: str, seed: int
) -> np.ndarray:
    """One refit on `problem.train`, forecasts of `problem.test`."""
    if name in problem.basic:
        result: np.ndarray = problem.basic[name][problem.test]
        return result
    selection = study.read_selection(problem.name, name)
    if models.family(name) == "econometric":
        full = np.full(len(problem.target), np.nan)
        for s, config in enumerate(selection["series_settings"]):
            rows = problem.test[problem.series[problem.test] == s]
            if len(rows):
                full[rows] = econometric.forecast(problem, data, name, config, s, rows)
        fitted: np.ndarray = full[problem.test]
        return fitted
    chosen = selection["B"]
    outcome = models.fit(
        problem,
        data,
        name,
        chosen["params"],
        seed=seed,
        max_epochs=chosen["max_epochs"],
        patience=study.PATIENCE,
        ablation=ablation,  # type: ignore[arg-type]
    )
    return outcome.predict(problem.test)


def _walk_job(job: tuple[str, str, int]) -> dict[str, Any]:
    """One model of one panel: a refit a test year, squared scaled error of every sample."""
    problem_name, key, year = job
    torch.set_num_threads(1)
    study._quiet()
    name, _, ablation = key.partition(":")
    full = problems.build(problem_name)
    hold_out = _stops_early(name)
    problem = year_problem(full, year, hold_out=hold_out)
    data = problems.scaled(problem)
    # every year is scored in the units of the original training period, so years add up
    scale = problems.scaled(full).scale[problem.test]
    deterministic = name in problem.basic or models.family(name) == "econometric"
    seeds = (0,) if deterministic else SEEDS
    errors = [
        (
            (
                problem.target[problem.test]
                - _forecast(problem, data, name, ablation or "trainable", s)
            )
            / scale
        )
        ** 2
        for s in seeds
    ]
    return {
        "problem": problem_name,
        "key": key,
        "year": year,
        "rows": problem.test.tolist(),
        "loss": np.mean(errors, axis=0).tolist(),
    }


def walk_forward(workers: int) -> dict[str, Any]:
    champions = json.loads(study.CHAMPIONS.read_text(encoding="utf-8"))
    jobs: list[tuple[str, str, int]] = []
    for name in problems.PANELS:
        full = problems.build(name)
        years = sorted({int(str(m)[:4]) for m in full.target_month[full.test]})
        chosen = champions[name]
        for role in ("C", "D", "H", "K"):
            jobs += [(name, chosen[role], year) for year in years]
    done = _pool(_walk_job, jobs, workers)
    out: dict[str, Any] = {}
    for name in problems.PANELS:
        full = problems.build(name)
        chosen = champions[name]
        series: dict[str, np.ndarray] = {}
        for role in ("C", "D", "H", "K"):
            loss = np.full(len(full.target), np.nan)
            for part in done:
                if part["problem"] == name and part["key"] == chosen[role]:
                    loss[part["rows"]] = part["loss"]
            _, series[role] = measures.monthly(full, full.test, loss[full.test])
        out[name] = {
            "models": {role: chosen[role] for role in series},
            "test_loss": {role: float(v.mean()) for role, v in series.items()},
            "D_against_C": statistics.compare(series["D"], series["C"]),
            "H_against_K": statistics.compare(series["H"], series["K"]),
        }
    return out


def size_problem(problem: problems.Problem, first: int, size: int) -> problems.Problem:
    """Training and stopping on `size` countries from `first` on, testing on `first`."""
    wanted = {(first + i) % len(problem.series_names) for i in range(size)}
    member = np.isin(problem.series, list(wanted))
    return replace(
        problem,
        train=problem.train[member[problem.train]],
        validation=problem.validation[member[problem.validation]],
        test=problem.test[problem.series[problem.test] == first],
    )


def _size_job(job: tuple[str, int, int, int]) -> dict[str, Any]:
    name, size, first, seed = job
    torch.set_num_threads(1)
    study._quiet()
    full = problems.build("n1_inflation")
    problem = size_problem(full, first, size)
    if size == len(full.series_names):
        problem = replace(problem, test=full.test)  # one model for every country
    # scaled needs each series it predicts to have trained
    data = _scaled_for(problem)
    chosen = study.read_selection("n1_inflation", name)["B"]
    outcome = models.fit(
        problem,
        data,
        name,
        chosen["params"],
        seed=seed,
        max_epochs=chosen["max_epochs"],
        patience=study.PATIENCE,
    )
    rows = problem.test
    scale = problems.scaled(full).scale[rows]
    loss = ((full.target[rows] - outcome.predict(rows)) / scale) ** 2
    return {
        "model": name,
        "size": size,
        "seed": seed,
        "series": full.series[rows].tolist(),
        "loss": loss.tolist(),
    }


def _scaled_for(problem: problems.Problem) -> problems.Scaled:
    """`scaled`, for a problem that trains on some of its series and predicts only those."""
    used = np.zeros(len(problem.target), dtype=bool)
    used[problem.train] = True
    trained = np.unique(problem.series[problem.train])
    keep = np.isin(problem.series, trained)
    mean_rows = problem.train
    reduced = replace(
        problem,
        windows=problem.windows[keep],
        static=problem.static[keep],
        target=problem.target[keep],
        series=np.searchsorted(trained, problem.series[keep]),
        series_names=tuple(problem.series_names[s] for s in trained),
        decision_month=problem.decision_month[keep],
        target_month=problem.target_month[keep],
        basic={k: v[keep] for k, v in problem.basic.items()},
        train=np.searchsorted(np.flatnonzero(keep), mean_rows),
        validation=np.searchsorted(np.flatnonzero(keep), problem.validation),
        test=np.arange(0),
    )
    part = problems.scaled(reduced)
    n = len(problem.target)
    x = np.zeros((n, *part.x.shape[1:]), dtype=np.float32)
    y = np.zeros(n, dtype=np.float32)
    center, scale = np.zeros(n), np.ones(n)
    static = problem.static.astype(np.float32)
    x[keep], y[keep], center[keep], scale[keep] = part.x, part.y, part.center, part.scale
    return problems.Scaled(x=x, static=static, y=y, center=center, scale=scale)


def size_experiment(workers: int) -> dict[str, Any]:
    champions = json.loads(study.CHAMPIONS.read_text(encoding="utf-8"))["n1_inflation"]
    table = champions["validation_losses"]
    machine = min((n for n in table if models.family(n) == "ml"), key=lambda n: table[n])
    names = [champions["D"], champions["H"], machine]
    count = len(problems.build("n1_inflation").series_names)
    jobs = [
        (name, size, first, seed)
        for name in names
        for size in SIZES
        for first in (range(count) if size < count else range(1))
        for seed in SEEDS
    ]
    done = _pool(_size_job, jobs, workers)
    out: dict[str, Any] = {"models": names, "sizes": list(SIZES), "test_loss": {}}
    for name in names:
        curve: dict[str, Any] = {}
        for size in SIZES:
            totals = np.zeros(count)
            numbers = np.zeros(count)
            for part in done:
                if part["model"] == name and part["size"] == size:
                    series = np.array(part["series"])
                    totals += np.bincount(series, weights=part["loss"], minlength=count)
                    numbers += np.bincount(series, minlength=count)
            per_country = totals / numbers
            curve[str(size)] = {
                "loss": float(per_country.mean()),
                "per_country": per_country.tolist(),
            }
        out["test_loss"][name] = curve
    return out


def _pool(function: Any, jobs: list[Any], workers: int) -> list[Any]:
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = "1"
    context = multiprocessing.get_context("spawn")
    out = []
    with ProcessPoolExecutor(workers, mp_context=context) as pool:
        for count, value in enumerate(pool.map(function, jobs, chunksize=1), start=1):
            out.append(value)
            if count % 25 == 0 or count == len(jobs):
                print(f"[{count}/{len(jobs)}]", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m prometheus.arena.v2.extensions")
    parser.add_argument("experiment", choices=("walk_forward", "size", "both"))
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    arguments = parser.parse_args()
    if arguments.experiment in ("walk_forward", "both"):
        study._write(
            study.OUTPUT / "results" / "walk_forward.json", walk_forward(arguments.workers)
        )
    if arguments.experiment in ("size", "both"):
        study._write(
            study.OUTPUT / "results" / "size_experiment.json", size_experiment(arguments.workers)
        )


if __name__ == "__main__":
    main()
