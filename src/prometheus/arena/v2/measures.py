"""The loss every model is scored by, the same for every family.

A regression error is divided by the series' standard deviation over its training samples, then
squared; a classification is scored by the Brier score. `monthly` averages over the series in each
target month, so that series which move together count as one observation.
"""

from __future__ import annotations

import numpy as np

from prometheus.arena.v2.problems import Problem, Scaled


def losses(problem: Problem, data: Scaled, rows: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    """One loss a sample; `forecast` is in the target's own units (or a probability)."""
    if len(forecast) != len(rows):
        raise ValueError("one forecast a sample")
    error = (problem.target[rows] - forecast) / data.scale[rows]
    result: np.ndarray = error**2
    return result


def monthly(
    problem: Problem, rows: np.ndarray, values: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(months in order, mean over the samples of each month)."""
    months, index = np.unique(problem.target_month[rows], return_inverse=True)
    total = np.bincount(index, weights=values, minlength=len(months))
    result: np.ndarray = total / np.bincount(index, minlength=len(months))
    return months, result


def score(problem: Problem, data: Scaled, rows: np.ndarray, forecast: np.ndarray) -> float:
    return float(monthly(problem, rows, losses(problem, data, rows, forecast))[1].mean())
