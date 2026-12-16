"""A second opinion on forecast comparisons, used to check the arena's own decision rule.

Nothing here is used by the arena's verdicts. It is written separately from them on purpose, so that
agreement between the two means something:

- `diebold_mariano`: the Diebold-Mariano (1995) test with a Newey-West long-run variance and the
  Harvey-Leybourne-Newbold (1997) small-sample correction;
- `block_bootstrap_means`: a moving-block bootstrap of column means, written on cumulative sums so
  that very many resamples are cheap;
- `model_confidence_set`: the Model Confidence Set of Hansen, Lunde and Nason (2011), T-max form;
- `holm_adjust` and `minimum_detectable_difference`.

Losses are always per period, lower is better.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True, slots=True)
class DieboldMariano:
    mean_difference: float
    """Mean of (loss a - loss b): negative means a is the more accurate."""
    statistic: float
    p_value: float
    lag: int


def newey_west_variance_of_mean(values: np.ndarray, lag: int) -> float:
    """Long-run variance of the sample mean with Bartlett weights up to `lag`."""
    n = len(values)
    if n < 2:
        raise ValueError("at least two observations are needed")
    if not 0 <= lag < n:
        raise ValueError("lag must be between 0 and n - 1")
    centred = values - values.mean()
    total = float(centred @ centred) / n
    for k in range(1, lag + 1):
        total += 2.0 * (1.0 - k / (lag + 1.0)) * float(centred[k:] @ centred[:-k]) / n
    return total / n


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, *, lag: int) -> DieboldMariano:
    """Two-sided test that two one-step-ahead forecasts are equally accurate."""
    if loss_a.shape != loss_b.shape or loss_a.ndim != 1:
        raise ValueError("the two loss series must be equally long vectors")
    difference = loss_a - loss_b
    n = len(difference)
    mean = float(difference.mean())
    variance = newey_west_variance_of_mean(difference, lag)
    if variance <= 0.0:
        return DieboldMariano(mean, 0.0, 1.0, lag)
    # HLN correction for a one-step horizon, then Student's t with n - 1 degrees of freedom.
    statistic = mean / math.sqrt(variance) * math.sqrt((n - 1) / n)
    return DieboldMariano(mean, statistic, float(2.0 * stats.t.sf(abs(statistic), n - 1)), lag)


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm's step-down adjusted p-values, in the order given."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


def block_bootstrap_means(
    values: np.ndarray, *, block: int, resamples: int, rng: np.random.Generator
) -> np.ndarray:
    """Moving-block bootstrap of the mean of each column of `(periods, series)` values.

    The same blocks are drawn for every column, so dependence between series is kept. Returns
    `(resamples, series)`.
    """
    if values.ndim != 2:
        raise ValueError("values must be a (periods, series) matrix")
    n = values.shape[0]
    if not 1 <= block <= n:
        raise ValueError("block must be between 1 and the number of periods")
    cumulative = np.vstack([np.zeros(values.shape[1]), np.cumsum(values, axis=0)])
    blocks = math.ceil(n / block)
    last = n - (blocks - 1) * block
    out = np.empty((resamples, values.shape[1]))
    for start in range(0, resamples, 4096):
        size = min(4096, resamples - start)
        starts = rng.integers(0, n - block + 1, size=(size, blocks))
        full = starts[:, :-1]
        total = (cumulative[full + block] - cumulative[full]).sum(axis=1)
        total += cumulative[starts[:, -1] + last] - cumulative[starts[:, -1]]
        out[start : start + size] = total / n
    return out


def model_confidence_set(
    losses: np.ndarray, *, block: int, resamples: int, rng: np.random.Generator
) -> list[float]:
    """MCS p-value of every column of `(periods, models)` losses (Hansen-Lunde-Nason, T-max).

    A model belongs to the confidence set at level `alpha` when its p-value is at least `alpha`:
    the set holds the best model with probability about `1 - alpha`.
    """
    if losses.ndim != 2 or losses.shape[1] < 2:
        raise ValueError("losses must have at least two models")
    means = losses.mean(axis=0)
    boot = block_bootstrap_means(losses, block=block, resamples=resamples, rng=rng)
    alive = list(range(losses.shape[1]))
    p_values = [1.0] * losses.shape[1]
    running = 0.0
    while len(alive) > 1:
        relative = means[alive] - means[alive].mean()
        sample = boot[:, alive] - boot[:, alive].mean(axis=1, keepdims=True)
        spread = np.sqrt(((sample - relative) ** 2).mean(axis=0))
        usable = spread > 0.0
        scale = np.where(usable, spread, 1.0)
        t = np.where(usable, relative / scale, 0.0)
        t_star = np.where(usable, (sample - relative) / scale, 0.0).max(axis=1)
        running = max(running, float((t_star >= t.max()).mean()))
        worst = alive[int(np.argmax(t))]
        p_values[worst] = running
        alive.remove(worst)
    return p_values


def minimum_detectable_difference(
    standard_error: float, *, confidence: float, power: float = 0.8
) -> float:
    """The smallest true mean loss difference a two-sided test at `confidence` would detect with
    probability `power`, by the usual normal approximation."""
    if standard_error < 0.0 or not 0.0 < confidence < 1.0 or not 0.0 < power < 1.0:
        raise ValueError("standard error must be non-negative and the levels inside (0, 1)")
    z_level = float(stats.norm.ppf(1.0 - (1.0 - confidence) / 2.0))
    return (z_level + float(stats.norm.ppf(power))) * standard_error
