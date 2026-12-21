"""Tail scores of PROTOCOL_ATLAS.md section 10.2, and their paired block-bootstrap comparison.

- **Shock-period loss**: losses on the samples whose realised target, centred and scaled by its
  series' training mean and standard deviation, is in the top 5% by absolute value. The samples are
  chosen from the target alone, so they are the same for every model. Losses are averaged per
  target date, as the panels' losses are.
- **Tail loss (ES5)**: the mean of a model's own largest 5% of per-date losses.

Comparisons with the champion resample target dates in moving blocks (one year of periods), the
same blocks for both models, and recompute the statistic on each resample.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np

SHARE = 0.05
RESAMPLES = 20_000
Statistic = Literal["mean", "es5"]


class TailError(ValueError):
    pass


def standardised(y: np.ndarray, center: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Each sample's target in its series' training units."""
    if np.any(np.asarray(scale) <= 0):
        raise TailError("scales must be positive")
    out: np.ndarray = (np.asarray(y, dtype=float) - center) / scale
    return out


def _count(n: int, share: float, minimum: int) -> int:
    if not 0.0 < share <= 1.0:
        raise TailError("share must lie in (0, 1]")
    return min(n, max(minimum, math.ceil(share * n)))


def shock_mask(z: np.ndarray, share: float = SHARE, minimum: int = 1) -> np.ndarray:
    """The samples whose |z| is among the largest `share` (at least `minimum`); ties at the
    threshold are all kept, so the choice does not depend on the order of the samples."""
    z = np.abs(np.asarray(z, dtype=float))
    if z.size == 0 or not np.all(np.isfinite(z)):
        raise TailError("values must be finite and not empty")
    k = _count(len(z), share, minimum)
    threshold = np.sort(z)[-k]
    out: np.ndarray = z >= threshold
    return out


def per_date(
    loss: np.ndarray, dates: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(dates that hold a chosen sample, the mean loss of their chosen samples)."""
    chosen = np.asarray(mask, dtype=bool)
    if not chosen.any():
        raise TailError("no sample chosen")
    keys, where = np.unique(np.asarray(dates)[chosen], return_inverse=True)
    sums = np.bincount(where, weights=np.asarray(loss, dtype=float)[chosen])
    counts = np.bincount(where)
    return keys, sums / counts


def es(losses: np.ndarray, share: float = SHARE) -> float:
    """Mean of the largest `share` of the losses (at least one)."""
    values = np.asarray(losses, dtype=float)
    if values.size == 0:
        raise TailError("no losses")
    k = _count(len(values), share, 1)
    return float(np.sort(values)[-k:].mean())


def block_indices(n: int, block: int, resamples: int, rng: np.random.Generator) -> np.ndarray:
    """(resamples, n) indices of a moving-block bootstrap."""
    if n < 1 or block < 1:
        raise TailError("need at least one date and a block of at least one")
    block = min(block, n)
    blocks = math.ceil(n / block)
    starts = rng.integers(0, n - block + 1, size=(resamples, blocks))
    out: np.ndarray = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(resamples, -1)
    return out[:, :n]


def compare(
    model: np.ndarray,
    champion: np.ndarray,
    statistic: Statistic,
    *,
    block: int,
    resamples: int = RESAMPLES,
    seed: int = 0,
) -> dict[str, float]:
    """Relative difference of the statistic, model against champion (positive: the model's tail
    is worse), its 90% interval and a two-sided bootstrap p-value. The arrays are per-date losses
    on the same dates, in date order."""
    a, b = np.asarray(model, dtype=float), np.asarray(champion, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise TailError("the two models need losses on the same dates")

    def stat(x: np.ndarray) -> np.ndarray:
        if statistic == "mean":
            out: np.ndarray = x.mean(axis=-1)
            return out
        k = _count(x.shape[-1], SHARE, 1)
        top: np.ndarray = np.sort(x, axis=-1)[..., -k:].mean(axis=-1)
        return top

    if statistic not in ("mean", "es5"):
        raise TailError(f"unknown statistic {statistic!r}")
    base = float(stat(b))
    if base <= 0:
        raise TailError("the champion's statistic must be positive")
    relative = float(stat(a)) / base - 1.0
    rows = block_indices(len(a), block, resamples, np.random.default_rng(seed))
    boot = stat(a[rows]) / np.maximum(stat(b[rows]), 1e-300) - 1.0
    p = min(1.0, 2.0 * min(float(np.mean(boot <= 0.0)), float(np.mean(boot >= 0.0))))
    low, high = np.quantile(boot, [0.05, 0.95])
    return {"relative": relative, "low": float(low), "high": float(high), "p": p}
