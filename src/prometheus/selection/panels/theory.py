"""Theory-derived inputs (protocol section 8.1), each computed from past and current values only.

Every function maps a series aligned by period to a series of the same length whose value at t
depends on values at t and before; values that cannot yet be computed are NaN. Nothing here fits a
statistic on the whole sample: the Hodrick-Prescott trend is the one-sided (filtered) trend, run
as a Kalman filter, so its value at t is what the filter knew at t.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

import numpy as np

from prometheus.selection.panels.core import STEP, Timing


def lag(x: np.ndarray, k: int = 1) -> np.ndarray:
    out = np.full(len(x), np.nan)
    if k < len(x):
        out[k:] = x[: len(x) - k]
    return out


def change(x: np.ndarray, k: int = 1) -> np.ndarray:
    """x[t] - x[t - k]."""
    out: np.ndarray = x - lag(x, k)
    return out


def rolling_mean(x: np.ndarray, k: int) -> np.ndarray:
    """Mean of the k periods ending at t; NaN unless all k are known."""
    out = np.full(len(x), np.nan)
    if k <= len(x):
        finite = np.isfinite(x)
        total = np.cumsum(np.concatenate([[0.0], np.where(finite, x, 0.0)]))
        count = np.cumsum(np.concatenate([[0], finite.astype(int)]))
        full = (count[k:] - count[:-k]) == k
        out[k - 1 :] = np.where(full, (total[k:] - total[:-k]) / k, np.nan)
    return out


def gap_to_mean(x: np.ndarray, k: int) -> np.ndarray:
    """x[t] minus the mean of x over the k periods ending at t."""
    out: np.ndarray = x - rolling_mean(x, k)
    return out


def hp_gap(x: np.ndarray, smoothing: float) -> np.ndarray:
    """x minus its one-sided Hodrick-Prescott trend.

    The trend is the Kalman filter of the local linear trend model whose smoother is the
    two-sided HP filter (trend slope innovations with variance 1/smoothing relative to the
    observation noise). It starts at the first two consecutive known values; a missing value
    only advances the filter (the gap there is NaN).
    """
    n = len(x)
    out = np.full(n, np.nan)
    if n < 3:
        return out
    pairs = np.flatnonzero(np.isfinite(x[:-1]) & np.isfinite(x[1:]))
    if not len(pairs):
        return out
    start = int(pairs[0])
    transition = np.array([[1.0, 1.0], [0.0, 1.0]])
    noise = np.array([[0.0, 0.0], [0.0, 1.0 / smoothing]])
    state = np.array([x[start + 1], x[start + 1] - x[start]])
    cov = np.eye(2) * 1e6
    for t in range(start + 2, n):
        state = transition @ state
        cov = transition @ cov @ transition.T + noise
        if not np.isfinite(x[t]):
            continue
        gain = cov[:, 0] / (cov[0, 0] + 1.0)
        state = state + gain * (x[t] - state[0])
        cov = cov - np.outer(gain, cov[0, :])
        out[t] = x[t] - state[0]
    return out


def sahm(rate: np.ndarray) -> np.ndarray:
    """Sahm-rule indicator: the 3-period mean of the rate minus its minimum over the previous 12."""
    smooth = rolling_mean(rate, 3)
    out = np.full(len(rate), np.nan)
    for t in range(14, len(rate)):
        out[t] = smooth[t] - np.min(smooth[t - 12 : t])
    return out


def available_at(
    source_periods: np.ndarray,
    source_values: np.ndarray,
    timing: Timing,
    periods: np.ndarray,
    panel_step: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """For each panel period, the latest source value published by the period's end, and whether
    there is one: (value or 0, 1 or 0). `timing` says when each source value is published."""
    published = timing.published(source_periods)
    order = np.argsort(published, kind="stable")
    published, ordered_values = published[order], source_values[order]
    finite = np.isfinite(ordered_values)
    published, ordered_values = published[finite], ordered_values[finite]
    if not len(ordered_values):
        return np.zeros(len(periods)), np.zeros(len(periods))
    ends = periods.astype("datetime64[M]") + np.timedelta64(panel_step - 1, "M")
    position = np.searchsorted(published, ends, side="right") - 1
    known = position >= 0
    value = np.where(known, ordered_values[np.clip(position, 0, None)], 0.0)
    return value, known.astype(float)


def cross_section(
    parts: Mapping[str, tuple[np.ndarray, np.ndarray]], how: Literal["mean", "median"] = "mean"
) -> tuple[np.ndarray, np.ndarray]:
    """Per period, the mean (or median) of the entities' finite values in that period.

    The value for a period reads only that period's values, so it is known when they are."""
    table: dict[int, list[float]] = {}
    for periods, values in parts.values():
        keys = periods.astype("datetime64[M]").astype(np.int64).tolist()
        for key, value in zip(keys, values.tolist(), strict=True):
            if np.isfinite(value):
                table.setdefault(key, []).append(value)
    ordered_keys = sorted(table)
    statistic = np.mean if how == "mean" else np.median
    return (
        np.array(ordered_keys, dtype="datetime64[M]"),
        np.array([float(statistic(table[k])) for k in ordered_keys], dtype=float),
    )


def same_period(source: tuple[np.ndarray, np.ndarray], periods: np.ndarray) -> np.ndarray:
    """The source's value of the same period (same release), NaN where it has none."""
    keys = source[0].astype("datetime64[M]").astype(np.int64).tolist()
    lookup = dict(zip(keys, source[1].tolist(), strict=True))
    wanted = periods.astype("datetime64[M]").astype(np.int64).tolist()
    return np.array([lookup.get(q, np.nan) for q in wanted], dtype=float)


def with_flag(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """An input from another source: zero where it is missing, with a 0/1 availability channel."""
    known = np.isfinite(values)
    return np.where(known, values, 0.0), known.astype(float)


def calendar(periods: np.ndarray, frequency: str) -> tuple[np.ndarray, np.ndarray]:
    """Sine and cosine of the month (or quarter) in the year."""
    months = periods.astype("datetime64[M]").astype(int) % 12
    per_year = 12 // STEP[frequency]
    position = months // STEP[frequency]
    angle = 2.0 * np.pi * position / per_year
    return np.sin(angle), np.cos(angle)
