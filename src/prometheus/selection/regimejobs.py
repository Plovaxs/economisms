"""Track T jobs for the regime models of PROTOCOL_ATLAS.md: the Markov-switching autoregression
(section 10.3) and the regime-gated ridge and gradient boosting (section 10.8).

`regimes` and `gated` work on one series and one set of expert inputs. This module puts them on a
panel's development problem (the test part already removed) and scores them on validation with
the arena's loss, like every other track T job.

- `ms_ar`: per series, on a regular grid of target dates (a missing period stays missing). The
  order is chosen by BIC up to one year of lags, at most 4, on the series' training targets. The
  Hamilton filter then runs over the whole development series with those parameters, and the
  forecast of a target date is the filter's one-step forecast made one period earlier. A series
  too short for the smallest model, and a sample whose needed lag is missing, gets the series'
  training mean; the record counts them.
- `regime_gated_ridge`, `regime_gated_gbm`: the gate is the filtered stress probability of the
  Markov-switching model fitted to the cross-series mean of the target on the training dates. It
  is read at each sample's decision date, so it uses data up to that date only. The experts read
  the arena's classical design (`classical.design`, the scaled window and the static inputs) and
  are searched with Optuna TPE (seed 100, 15 random draws first), as the arena's classical models
  are.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from typing import Any, cast

import numpy as np

from prometheus.selection import gated, regimes

PERIODS = {"M": 12, "Q": 4, "A": 1}
MODELS = ("ms_ar", "regime_gated_ridge", "regime_gated_gbm")
SAMPLER_SEED, TRIALS_RANDOM = 100, 15


class RegimeJobError(ValueError):
    pass


def step_months(frequency: str) -> int:
    if frequency not in PERIODS:
        raise RegimeJobError(
            f"regime models need a monthly, quarterly or annual panel, not {frequency!r}"
        )
    return 12 // PERIODS[frequency]


def grid(start: np.datetime64, end: np.datetime64, step: int) -> np.ndarray:
    first, last = (
        int(start.astype("datetime64[M]").astype(np.int64)),
        int(end.astype("datetime64[M]").astype(np.int64)),
    )
    return np.arange(first, last + 1, step).astype("datetime64[M]")


def position(on: np.ndarray, months: np.ndarray) -> np.ndarray:
    """Index of each month on the grid; refuses months off the grid."""
    where = np.searchsorted(on, months.astype("datetime64[M]"))
    inside = where < len(on)
    if not inside.all() or np.any(
        on[np.minimum(where, len(on) - 1)] != months.astype("datetime64[M]")
    ):
        raise RegimeJobError("a date lies off the panel's grid")
    return where


def known_values(problem: Any, mine: np.ndarray, on: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fill grid periods with no target sample from the windows' target channel at lag 0: the
    value at each sample's decision date, which the sample's own window holds. This restores the
    dates the split's gap drops (known when the next date is forecast); a period missing from
    the data is in no window and stays missing."""
    if problem.target_channel is None:
        return y
    decisions = problem.decision_month[mine].astype("datetime64[M]")
    where = np.searchsorted(on, decisions)
    inside = (where < len(on)) & (on[np.minimum(where, len(on) - 1)] == decisions)
    out = y.copy()
    known = problem.windows[mine, -1, problem.target_channel]
    empty = inside & np.isnan(out[np.minimum(where, len(on) - 1)])
    out[where[empty]] = known[empty]
    return out


def _rows(problem: Any) -> np.ndarray:
    return np.sort(np.concatenate([problem.train, problem.validation]))


# --- the Markov-switching autoregression ----------------------------------------------------------


def _select(y_train: np.ndarray, max_order: int) -> regimes.Fit | None:
    """The BIC choice at the highest order the sample allows; None if not even order 0 fits."""
    for top in range(max_order, -1, -1):
        try:
            return regimes.select(y_train, top)
        except regimes.RegimeError:
            continue
    return None


def ms_ar(problem: Any, frequency: str) -> tuple[np.ndarray, dict[str, Any]]:
    """Forecasts for every development row, and the record of the fits."""
    step = step_months(frequency)
    max_order = min(regimes.MAX_ORDER, PERIODS[frequency])
    rows = _rows(problem)
    forecast = np.full(len(problem.target), np.nan)
    record: dict[str, Any] = {}
    fallback = 0
    train = np.zeros(len(problem.target), dtype=bool)
    train[problem.train] = True
    for s in np.unique(problem.series[rows]):
        mine = rows[problem.series[rows] == s]
        months = problem.target_month[mine].astype("datetime64[M]")
        on = grid(months.min() - np.timedelta64(step, "M"), months.max(), step)
        y = np.full(len(on), np.nan)
        y[position(on, months)] = problem.target[mine]
        y = known_values(problem, mine, on, y)
        own_train = mine[train[mine]]
        mean = float(np.mean(problem.target[own_train])) if len(own_train) else 0.0
        last_train = (
            int(position(on, problem.target_month[own_train].astype("datetime64[M]")).max())
            if len(own_train)
            else -1
        )
        name = str(problem.series_names[s])
        chosen = _select(y[: last_train + 1], max_order) if last_train >= 0 else None
        if chosen is None:
            forecast[mine] = mean
            fallback += len(mine)
            record[name] = {"fitted": False}
            continue
        ahead = regimes.run_filter(chosen.params, y).forecast
        made = ahead[position(on, months) - 1]
        missing = ~np.isfinite(made)
        fallback += int(missing.sum())
        forecast[mine] = np.where(missing, mean, made)
        record[name] = {
            "fitted": True,
            "order": chosen.params.order,
            "bic": chosen.bic,
            "stay_calm": float(chosen.params.transition[0, 0]),
            "stay_stress": float(chosen.params.transition[1, 1]),
        }
    return forecast, {"series": record, "fallback_rows": fallback, "max_order": max_order}


# --- the regime-gated models -------------------------------------------------------------------


def gates(problem: Any, frequency: str) -> tuple[np.ndarray, dict[str, Any]]:
    """The gate value of every development row: the stress probability at its decision date."""
    step = step_months(frequency)
    rows = _rows(problem)
    targets = problem.target_month[rows].astype("datetime64[M]")
    decisions = problem.decision_month.astype("datetime64[M]")
    on = grid(min(decisions[rows].min(), targets.min()), targets.max(), step)
    series = gated.pooled(problem.target[rows], targets, on)
    train_end = (
        int(position(on, problem.target_month[problem.train].astype("datetime64[M]")).max()) + 1
    )
    chosen = _select(series[:train_end], min(regimes.MAX_ORDER, PERIODS[frequency]))
    if chosen is None:
        raise RegimeJobError("the pooled target is too short for the gate's Markov-switching model")
    stress = regimes.run_filter(chosen.params, series).stress
    out = np.full(len(problem.target), np.nan)
    out[rows] = stress[position(on, decisions[rows])]
    return out, {"order": chosen.params.order, "bic": chosen.bic}


def gated_search(problem: Any, name: str, frequency: str, trials: int) -> dict[str, Any]:
    import optuna

    from prometheus.arena.v2 import classical, measures, problems

    model = cast(gated.Name, name)
    data = problems.scaled(problem)
    g, gate_record = gates(problem, frequency)
    train, validation = problem.train, problem.validation
    history: list[dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        params = gated.space(trial, model, tuple(problem.lookbacks))
        record: dict[str, Any] = {"number": trial.number, "params": params}
        began = time.perf_counter()
        lookback = int(params["lookback"])
        try:
            fitted = gated.fit(
                model,
                params,
                classical.design(problem, data, train, lookback),
                data.y[train].astype(float),
                g[train],
                seed=SAMPLER_SEED,
            )
            scaled = fitted.predict(
                classical.design(problem, data, validation, lookback), g[validation]
            )
            forecast = scaled * data.scale[validation] + data.center[validation]
            loss = measures.score(problem, data, validation, forecast)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
            record["error"] = f"{type(error).__name__}: {error}"[:300]
            loss = math.inf
        else:
            record |= {"validation_loss": loss, "parameters": fitted.parameters}
        record["seconds"] = round(time.perf_counter() - began, 3)
        history.append(record)
        return loss if math.isfinite(loss) else math.inf

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=SAMPLER_SEED, n_startup_trials=TRIALS_RANDOM)
    optuna.create_study(direction="minimize", sampler=sampler).optimize(objective, n_trials=trials)
    usable = [r for r in history if "validation_loss" in r]
    if not usable:
        raise RegimeJobError(f"{name}: every trial failed")
    best = min(usable, key=lambda r: r["validation_loss"])
    return {
        "validation_loss": best["validation_loss"],
        "best": {"trial": best["number"], "params": best["params"]},
        "trials": history,
        "gate": gate_record,
        "search_seed": SAMPLER_SEED,
    }


def run(problem: Any, model: str, frequency: str, trials: int) -> dict[str, Any]:
    """One track T regime job on a development problem (no test row exists in it)."""
    from prometheus.arena.v2 import measures, problems

    if len(problem.test):
        raise RegimeJobError("regime jobs take the development problem, without its test part")
    if model == "ms_ar":
        forecast, record = ms_ar(problem, frequency)
        data = problems.scaled(problem)
        rows = problem.validation
        return {
            "validation_loss": measures.score(problem, data, rows, forecast[rows]),
            "record": record,
        }
    if model in gated.NAMES:
        return gated_search(problem, model, frequency, trials)
    raise RegimeJobError(f"unknown regime model {model!r}")


def applies(entry: Mapping[str, Any]) -> bool:
    """Regression panels at a monthly, quarterly or annual frequency (sections 10.3 and 10.8)."""
    return entry.get("kind") is None and entry.get("frequency") in PERIODS
