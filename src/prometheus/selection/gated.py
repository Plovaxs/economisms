"""Regime-gated models (PROTOCOL_ATLAS.md section 10.8).

A gate p_t, the filtered stress probability of a two-regime Markov-switching autoregression
(`regimes`) fitted to the panel's target on the training part, weights two experts:

    forecast_t = p_t * stress_expert(x_t) + (1 - p_t) * normal_expert(x_t)

The stress expert is fitted with sample weights p_t, the normal expert with 1 - p_t; each expert's
weights are scaled to a mean of one, so a penalty means the same in both. p_t at a sample's
decision period uses data up to that period only. The experts are ridge regressions
(`regime_gated_ridge`) or histogram gradient boosting (`regime_gated_gbm`), with the settings the
second arena searches for `ridge` and `gradient_boosting`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import optuna
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from prometheus.selection import regimes

Name = Literal["regime_gated_ridge", "regime_gated_gbm"]
NAMES: tuple[Name, ...] = ("regime_gated_ridge", "regime_gated_gbm")
MIN_WEIGHT = 1e-6
"""An expert whose weights sum to less than this share of the samples is not fitted: the other
expert stands in for it."""


class GateError(ValueError):
    pass


@dataclass(frozen=True)
class Gate:
    fit: regimes.Fit
    stress: np.ndarray
    """(periods,): Pr(stress | data up to the period), over every period of the gate series."""


def gate(series: np.ndarray, train_end: int, max_order: int = regimes.MAX_ORDER) -> Gate:
    """Fit the Markov-switching model on `series[:train_end]` (the training periods) and filter
    the whole series with those parameters."""
    values = np.asarray(series, dtype=float)
    if not 0 < train_end <= len(values):
        raise GateError("train_end must lie within the series")
    chosen = regimes.select(values[:train_end], max_order)
    stress = regimes.run_filter(chosen.params, values).stress
    return Gate(chosen, stress)


def pooled(target: np.ndarray, periods: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """The cross-series mean of a panel's target in each period of `grid`; NaN for a period
    with no sample, so the gate's filter passes through it without filling it."""
    target = np.asarray(target, dtype=float)
    if not np.all(np.isfinite(target)):
        raise GateError("targets must be finite")
    where = np.searchsorted(grid, periods)
    if np.any(where >= len(grid)) or np.any(grid[np.minimum(where, len(grid) - 1)] != periods):
        raise GateError("every sample period must be on the grid")
    sums = np.bincount(where, weights=target, minlength=len(grid))
    counts = np.bincount(where, minlength=len(grid))
    out: np.ndarray = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    return out


@dataclass(frozen=True)
class Fitted:
    predict: Callable[[np.ndarray, np.ndarray], np.ndarray]
    """(inputs, gate values) to forecasts."""
    parameters: int


def _expert(name: Name, p: Mapping[str, Any], seed: int) -> Ridge | HistGradientBoostingRegressor:
    if name == "regime_gated_ridge":
        return Ridge(alpha=float(p["alpha"]))
    return HistGradientBoostingRegressor(
        learning_rate=float(p["learning_rate"]),
        max_iter=int(p["rounds"]),
        max_leaf_nodes=int(p["leaves"]),
        min_samples_leaf=int(p["min_leaf"]),
        l2_regularization=float(p["l2"]),
        early_stopping=False,
        random_state=seed,
    )


def _size(model: Ridge | HistGradientBoostingRegressor) -> int:
    if isinstance(model, Ridge):
        return int(np.size(model.coef_)) + 1
    return int(sum(len(tree.nodes) for stage in model._predictors for tree in stage))


def fit(
    name: Name, p: Mapping[str, Any], x: np.ndarray, y: np.ndarray, g: np.ndarray, *, seed: int
) -> Fitted:
    """Fit both experts on training samples `x`, `y` with their gate values `g`."""
    if name not in NAMES:
        raise GateError(f"unknown model {name!r}")
    g = np.asarray(g, dtype=float)
    if g.shape != y.shape or len(x) != len(y):
        raise GateError("inputs, targets and gate values must have one row per sample")
    if not np.all((g >= 0.0) & (g <= 1.0)):
        raise GateError("gate values must lie in [0, 1]")
    experts: list[Ridge | HistGradientBoostingRegressor | None] = []
    for weights in (1.0 - g, g):
        if weights.sum() < MIN_WEIGHT * len(weights):
            experts.append(None)
            continue
        model = _expert(name, p, seed)
        model.fit(x, y, sample_weight=weights / weights.mean())
        experts.append(model)
    # the two weights sum to one per sample, so at least one expert is always fitted
    normal, stress = experts
    calm_model = normal if normal is not None else stress
    stress_model = stress if stress is not None else normal
    assert calm_model is not None and stress_model is not None  # noqa: S101

    def predict(inputs: np.ndarray, gates: np.ndarray) -> np.ndarray:
        gates = np.asarray(gates, dtype=float)
        out: np.ndarray = gates * stress_model.predict(inputs) + (1.0 - gates) * calm_model.predict(
            inputs
        )
        return out

    size = _size(calm_model) + (0 if stress_model is calm_model else _size(stress_model))
    return Fitted(predict, size)


def space(trial: optuna.Trial, name: Name, lookbacks: tuple[int, ...]) -> dict[str, Any]:
    """One draw of the settings; the same ranges as the arena's `ridge` and `gradient_boosting`."""
    p: dict[str, Any] = {"lookback": trial.suggest_categorical("lookback", list(lookbacks))}
    if name == "regime_gated_ridge":
        p["alpha"] = trial.suggest_float("alpha", 1e-4, 1e4, log=True)
        return p
    p["learning_rate"] = trial.suggest_float("learning_rate", 0.005, 0.2, log=True)
    p["l2"] = trial.suggest_float("l2", 1e-3, 100.0, log=True)
    p["rounds"] = trial.suggest_int("rounds", 25, 1000, log=True)
    p["leaves"] = trial.suggest_int("leaves", 3, 63, log=True)
    p["min_leaf"] = trial.suggest_int("min_leaf", 5, 200, log=True)
    return p
