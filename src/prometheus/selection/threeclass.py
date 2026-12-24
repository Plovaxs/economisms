"""T08's three-class score from its two binary panels (amendment of 2026-12-24).

T08 is built as two binary panels (a hike next month, a cut next month) because the arena scores
binary outcomes. A model's two forecasts become one three-class forecast: hike and cut as given,
hold = 1 - hike - cut; where hike + cut exceeds 1, the two are rescaled to sum to 1 and hold is
0. The three-class Brier score (summed over classes) is then computed against the month's actual
decision. The two panels must cover the same months in the same order.
"""

from __future__ import annotations

import numpy as np

from prometheus.arena.v2.problems import Problem

CLASSES = ("hike", "hold", "cut")


def combine(hike: np.ndarray, cut: np.ndarray) -> np.ndarray:
    """(n, 3) probabilities of hike, hold and cut."""
    h = np.clip(np.asarray(hike, dtype=float), 0.0, 1.0)
    c = np.clip(np.asarray(cut, dtype=float), 0.0, 1.0)
    total = h + c
    over = total > 1.0
    h = np.where(over, h / np.where(over, total, 1.0), h)
    c = np.where(over, c / np.where(over, total, 1.0), c)
    result: np.ndarray = np.column_stack([h, np.maximum(1.0 - h - c, 0.0), c])
    return result


def outcomes(hike: np.ndarray, cut: np.ndarray) -> np.ndarray:
    """The class index of each month; a month cannot be both a hike and a cut."""
    h, c = np.asarray(hike) == 1.0, np.asarray(cut) == 1.0
    if np.any(h & c):
        raise ValueError("a month is both a hike and a cut")
    out: np.ndarray = np.where(h, 0, np.where(c, 2, 1))
    return out


def aligned(hike_panel: Problem, cut_panel: Problem, rows: np.ndarray) -> None:
    """Refuse two panels whose rows are not the same months."""
    same = np.array_equal(
        hike_panel.target_month[rows], cut_panel.target_month[rows]
    ) and np.array_equal(hike_panel.series[rows], cut_panel.series[rows])
    if not same or len(hike_panel.target) != len(cut_panel.target):
        raise ValueError("the hike and cut panels do not cover the same months")


def brier(
    hike_panel: Problem, cut_panel: Problem, rows: np.ndarray, p_hike: np.ndarray, p_cut: np.ndarray
) -> float:
    """Three-class Brier score of the combined forecasts on `rows`."""
    aligned(hike_panel, cut_panel, rows)
    probabilities = combine(p_hike, p_cut)
    onehot = np.eye(3)[outcomes(hike_panel.target[rows], cut_panel.target[rows])]
    return float(np.mean(np.sum((probabilities - onehot) ** 2, axis=1)))
