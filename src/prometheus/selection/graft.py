"""The linear-skip transplant of PROTOCOL_ATLAS.md section 10.5.

A ridge regression on the flattened input window is fitted on the training part, with its penalty
chosen by validation loss from 13 values (1e-4 to 1e2, log spaced). A deep model, with its searched
settings unchanged, is then fitted on the ridge's residuals (training rows to fit, validation rows
to stop early, exactly as in the search), and the forecast is the sum. Three seeds, mean
prediction. The grafted model is built from validation results, so it is reported beside the
entry and is never a champion.

Everything is in the arena's standardised target units until the end, where the sum is turned back
into the target's own units with the same per-sample centre and scale the arena uses. The arena's
code is imported, not changed: the deep model sees a copy of the scaled data whose target is the
ridge residual.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from prometheus.arena.v2 import classical, models
from prometheus.arena.v2.problems import Problem, Scaled

PENALTIES = tuple(float(v) for v in np.logspace(-4.0, 2.0, 13))
SEEDS = (0, 1, 2)


class GraftError(ValueError):
    pass


@dataclass(frozen=True)
class Ridge:
    penalty: float
    intercept: float
    coefficients: np.ndarray
    lookback: int
    validation_loss: float
    """Mean squared error of the standardised target on the validation rows."""
    losses: tuple[float, ...]
    """Validation loss of every penalty in `PENALTIES`, in order."""

    def predict(self, problem: Problem, data: Scaled, rows: np.ndarray) -> np.ndarray:
        """Standardised forecasts."""
        inputs = classical.design(problem, data, rows, self.lookback)
        out: np.ndarray = inputs @ self.coefficients + self.intercept
        return out


def _solve(x: np.ndarray, y: np.ndarray, penalty: float) -> tuple[float, np.ndarray]:
    mean_x, mean_y = x.mean(axis=0), float(y.mean())
    centred = x - mean_x
    gram = centred.T @ centred + penalty * len(y) * np.eye(x.shape[1])
    beta = np.linalg.solve(gram, centred.T @ (y - mean_y))
    return mean_y - float(mean_x @ beta), beta


def fit_ridge(problem: Problem, data: Scaled, lookback: int) -> Ridge:
    """Ridge on the flattened window (and static inputs) of `lookback` periods.

    The penalty is per sample (the loss is the mean squared error plus penalty times the squared
    coefficients), so one grid serves panels of every size. Ties go to the larger penalty.
    """
    if problem.kind != "regression":
        raise GraftError(f"{problem.name}: the transplant is defined for regression panels")
    x_train = classical.design(problem, data, problem.train, lookback)
    y_train = data.y[problem.train].astype(np.float64)
    x_validation = classical.design(problem, data, problem.validation, lookback)
    y_validation = data.y[problem.validation].astype(np.float64)
    fits = [_solve(x_train, y_train, penalty) for penalty in PENALTIES]
    losses = tuple(
        float(np.mean((x_validation @ beta + intercept - y_validation) ** 2))
        for intercept, beta in fits
    )
    best = min(range(len(PENALTIES)), key=lambda i: (losses[i], -PENALTIES[i]))
    intercept, beta = fits[best]
    return Ridge(PENALTIES[best], intercept, beta, lookback, losses[best], losses)


@dataclass(frozen=True)
class Grafted:
    name: str
    ridge: Ridge
    seeds: tuple[int, ...]
    predict: Callable[[np.ndarray], np.ndarray]
    """Forecasts in the target's own units: ridge plus the mean of the seeds' deep forecasts."""
    ridge_only: Callable[[np.ndarray], np.ndarray]
    """The ridge alone, in the target's own units (the second comparison of section 10.5)."""
    records: tuple[dict[str, Any], ...]


def residual_view(problem: Problem, data: Scaled, ridge: Ridge) -> Scaled:
    """The scaled data with the target replaced by the ridge's residual on every row."""
    every = np.arange(len(problem.target))
    residual = data.y - ridge.predict(problem, data, every).astype(data.y.dtype)
    return replace(data, y=residual)


def graft(
    problem: Problem,
    data: Scaled,
    name: str,
    params: dict[str, Any],
    *,
    max_epochs: int,
    patience: int,
    seeds: Sequence[int] = SEEDS,
) -> Grafted:
    """Fit the ridge, then `name` with `params` on its residuals, once per seed."""
    if not models.is_network(name):
        raise GraftError(f"{name}: only a network is grafted")
    ridge = fit_ridge(problem, data, int(params["lookback"]))
    view = residual_view(problem, data, ridge)
    outcomes = [
        models.fit(problem, view, name, params, seed=seed, max_epochs=max_epochs, patience=patience)
        for seed in seeds
    ]

    def ridge_only(rows: np.ndarray) -> np.ndarray:
        out: np.ndarray = ridge.predict(problem, data, rows) * data.scale[rows] + data.center[rows]
        return out

    def predict(rows: np.ndarray) -> np.ndarray:
        # each outcome returns (deep forecast) * scale + centre; adding the ridge's part in the
        # same units gives (ridge + deep) * scale + centre
        deep = np.mean([o.predict(rows) for o in outcomes], axis=0)
        out: np.ndarray = deep + ridge.predict(problem, data, rows) * data.scale[rows]
        return out

    records = tuple(
        {"seed": seed, "parameters": o.parameters, **(o.run.record() if o.run else {})}
        for seed, o in zip(seeds, outcomes, strict=True)
    )
    return Grafted(name, ridge, tuple(seeds), predict, ridge_only, records)


def pick_donors(
    validation_losses: dict[str, float], deep: Sequence[str], count: int = 2
) -> list[str]:
    """The `count` deep models with the lowest validation loss (ties by name)."""
    ranked = sorted((validation_losses[n], n) for n in deep if n in validation_losses)
    if len(ranked) < count:
        raise GraftError(f"{len(ranked)} deep models have a validation loss, {count} are needed")
    return [n for _, n in ranked[:count]]
