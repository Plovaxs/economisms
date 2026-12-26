"""Comparing two models on one problem, month by month (protocol section 6)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from prometheus.arena import inference

BLOCK = 12
RESAMPLES = 20_000
MARGIN = 0.02
LEVEL = 0.05


def compare(
    a: np.ndarray, b: np.ndarray, *, block: int = BLOCK, resamples: int = RESAMPLES, seed: int = 0
) -> dict[str, float]:
    """`a` against `b`, both monthly losses: a negative difference means `a` is more accurate."""
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("the two loss series must be equally long vectors")
    if a.size < 2:
        raise ValueError("at least two months are needed to compare two loss series")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("a loss series holds a missing or infinite value")
    if float(b.mean()) == 0.0:
        raise ValueError("the reference's mean loss is zero, so no relative difference exists")
    difference = a - b
    mean = float(difference.mean())
    boot = inference.block_bootstrap_means(
        difference[:, None], block=block, resamples=resamples, rng=np.random.default_rng(seed)
    )[:, 0]
    reference = float(b.mean())
    # two-sided: how often a bootstrap world with no difference strays as far as the one seen
    p = (int(np.sum(np.abs(boot - mean) >= abs(mean))) + 1) / (resamples + 1)
    low90, high90 = np.quantile(boot, [0.05, 0.95])
    low95, high95 = np.quantile(boot, [0.025, 0.975])
    dm = inference.diebold_mariano(a, b, lag=min(block, len(a) - 1))
    return {
        "difference": mean,
        "relative_difference": mean / reference,
        "p_value": float(p),
        "interval90_low": float(low90),
        "interval90_high": float(high90),
        "interval95_low": float(low95),
        "interval95_high": float(high95),
        "margin": MARGIN * reference,
        "standard_error": float(boot.std()),
        "minimum_detectable_relative_difference": inference.minimum_detectable_difference(
            float(boot.std()), confidence=1.0 - LEVEL
        )
        / reference,
        "diebold_mariano_p": dm.p_value,
    }


def decide(result: dict[str, float], adjusted_p: float) -> str:
    """better / worse / equivalent / inconclusive. Not significant is never read as equal."""
    if adjusted_p < LEVEL:
        return "better" if result["difference"] < 0 else "worse"
    margin = result["margin"]
    if result["interval90_low"] > -margin and result["interval90_high"] < margin:
        return "equivalent"
    return "inconclusive"


def family_of_comparisons(
    pairs: Sequence[tuple[str, np.ndarray, np.ndarray]], *, block: int = BLOCK
) -> dict[str, dict[str, Any]]:
    """Each named (a, b) pair, with Holm's correction over the whole set."""
    results = {name: compare(a, b, block=block) for name, a, b in pairs}
    adjusted = inference.holm_adjust([r["p_value"] for r in results.values()])
    return {
        name: {**r, "p_holm": p, "decision": decide(r, p)}
        for (name, r), p in zip(results.items(), adjusted, strict=True)
    }


def confidence_set(losses: dict[str, np.ndarray], *, seed: int = 0) -> dict[str, float]:
    """Model Confidence Set p-value of each model; a model is in the 90% set when p >= 0.10."""
    names = list(losses)
    matrix = np.column_stack([losses[n] for n in names])
    values = inference.model_confidence_set(
        matrix, block=BLOCK, resamples=10_000, rng=np.random.default_rng(seed)
    )
    return dict(zip(names, values, strict=True))
