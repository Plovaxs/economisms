"""T08's three-class combination."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from prometheus.selection import threeclass
from tests.unit.test_theory_models import _problem


def test_combine_keeps_probabilities_valid() -> None:
    got = threeclass.combine(np.array([0.2, 0.7, 1.4]), np.array([0.1, 0.6, -0.2]))
    assert np.allclose(got.sum(axis=1), 1.0) and np.all(got >= 0)
    assert np.allclose(got[0], [0.2, 0.7, 0.1])
    assert np.allclose(got[1], [0.7 / 1.3, 0.0, 0.6 / 1.3])
    assert np.allclose(got[2], [1.0, 0.0, 0.0])


def test_outcomes_and_brier() -> None:
    assert threeclass.outcomes(np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])).tolist() == [
        0,
        1,
        2,
    ]
    with pytest.raises(ValueError, match="both"):
        threeclass.outcomes(np.array([1.0]), np.array([1.0]))
    hike = _problem("T08_hike", True)
    cut = replace(hike, target=np.where(hike.target == 1.0, 0.0, (hike.series == 1).astype(float)))
    rows = hike.validation
    perfect = threeclass.brier(hike, cut, rows, hike.target[rows], cut.target[rows])
    assert perfect == 0.0
    flat = threeclass.brier(hike, cut, rows, np.full(len(rows), 1 / 3), np.full(len(rows), 1 / 3))
    assert np.isclose(flat, 2 / 3)
    shifted = replace(cut, target_month=cut.target_month + np.timedelta64(1, "M"))
    with pytest.raises(ValueError, match="same months"):
        threeclass.brier(hike, shifted, rows, hike.target[rows], cut.target[rows])
