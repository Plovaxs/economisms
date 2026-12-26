"""Combination, shrinkage and switching against the basic rule.

Protocol: docs/model_selection/PROTOCOL_IMPROVEMENT.md. Pure functions on the predictions that the
track T evaluation stores; nothing here reads a panel.

- X1 `combine`: the equal-weight mean of HX4's three models (a deterministic model serves every
  seed);
- X2 `choose_weight` and `shrink`: λ·champion + (1 − λ)·basic rule, λ on a 0.1 grid chosen on
  validation, ties towards the basic rule;
- X3 `date_turbulence`, `threshold`, `switch_mask` and `switch`: the basic rule for target dates
  whose latest known turbulence (date d − h, or the last date before it with a value) is above the
  training dates' 80th percentile, the champion otherwise;
- `primary`: each candidate against the basic rule, one block length per panel, Holm over panels.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from prometheus.arena import inference
from prometheus.arena.v2 import statistics

GRID = tuple(round(0.1 * i, 1) for i in range(11))
QUANTILE = 0.8


def per_seed(forecasts: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Every forecast as (seeds, samples); a 1-D (deterministic) forecast serves every seed."""
    seeds = {f.shape[0] for f in forecasts if f.ndim == 2}
    if len(seeds) > 1:
        raise ValueError(f"the forecasts have different numbers of seeds: {sorted(seeds)}")
    count = seeds.pop() if seeds else 1
    out = [np.broadcast_to(f, (count, f.shape[-1])) if f.ndim == 1 else f for f in forecasts]
    if len({f.shape for f in out}) > 1:
        raise ValueError("the forecasts cover different samples")
    return out


def combine(forecasts: Sequence[np.ndarray]) -> np.ndarray:
    """X1: the equal-weight mean of the forecasts, seed by seed."""
    if not forecasts:
        raise ValueError("nothing to combine")
    result: np.ndarray = np.mean(np.stack(per_seed(forecasts)), axis=0)
    return result


def shrink(champion: np.ndarray, basic: np.ndarray, weight: float) -> np.ndarray:
    """X2: weight * champion + (1 - weight) * basic rule, seed by seed."""
    if not 0.0 <= weight <= 1.0:
        raise ValueError("the weight must lie in [0, 1]")
    c, b = per_seed([champion, basic])
    result: np.ndarray = weight * c + (1.0 - weight) * b
    return result


def choose_weight(
    champion: np.ndarray, basic: np.ndarray, loss: Callable[[np.ndarray], float]
) -> float:
    """X2's λ: the grid value with the lowest validation `loss`; a tie goes to the smaller λ.

    `loss` takes a (seeds, samples) validation forecast and returns its mean loss over seeds."""
    best, best_loss = GRID[0], float(loss(shrink(champion, basic, GRID[0])))
    for weight in GRID[1:]:
        value = float(loss(shrink(champion, basic, weight)))
        if value < best_loss:
            best, best_loss = weight, value
    return best


def date_turbulence(turbulence: np.ndarray, periods: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(periods with a value, the mean turbulence of their samples), periods sorted.

    `turbulence` is per sample (`robustness.turbulence`); `periods` are integer target periods on
    the panel's grid, so a gap is a period that does not appear."""
    finite = np.isfinite(turbulence)
    unique, inverse = np.unique(periods[finite], return_inverse=True)
    sums = np.bincount(inverse, weights=turbulence[finite])
    return unique, sums / np.bincount(inverse)


def threshold(
    known_periods: np.ndarray, known_values: np.ndarray, train_periods: np.ndarray
) -> float:
    """The 80th percentile of the date turbulence over the training dates."""
    values = known_values[np.isin(known_periods, train_periods)]
    if values.size == 0:
        raise ValueError("no training date has a turbulence value")
    return float(np.quantile(values, QUANTILE))


def switch_mask(
    target_periods: np.ndarray,
    known_periods: np.ndarray,
    known_values: np.ndarray,
    limit: float,
    horizon: int = 1,
) -> np.ndarray:
    """True where the basic rule is used: the latest turbulence known at the forecast date is above
    `limit`. Known at the forecast date: periods up to target - horizon. No value yet: False (the
    champion)."""
    index = np.searchsorted(known_periods, target_periods - horizon, side="right") - 1
    mask = np.zeros(target_periods.shape, dtype=bool)
    seen = index >= 0
    mask[seen] = known_values[index[seen]] > limit
    return mask


def switch(champion: np.ndarray, basic: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """X3: the basic rule's forecast where `mask` is True, the champion's elsewhere, per seed."""
    c, b = per_seed([champion, basic])
    result: np.ndarray = np.where(mask[None, :], b, c)
    return result


def primary(
    pairs: Mapping[str, tuple[np.ndarray, np.ndarray, int]],
    resamples: int = statistics.RESAMPLES,
) -> dict[str, dict[str, Any]]:
    """{panel: (candidate's losses per date, basic rule's, block)}: compared, Holm over the panels,
    decided. Block 1 is the plain bootstrap (T11, T15)."""
    results = {
        panel: statistics.compare(a, b, block=block, resamples=resamples)
        for panel, (a, b, block) in pairs.items()
    }
    adjusted = inference.holm_adjust([r["p_value"] for r in results.values()])
    return {
        panel: {**r, "p_holm": p, "decision": statistics.decide(r, p)}
        for (panel, r), p in zip(results.items(), adjusted, strict=True)
    }
