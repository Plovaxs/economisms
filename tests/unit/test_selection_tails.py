"""Tail scores of PROTOCOL_ATLAS.md section 10.2."""

from __future__ import annotations

import numpy as np
import pytest

from prometheus.selection import tails


def test_shock_samples_come_from_the_target_alone() -> None:
    z = tails.standardised(
        np.array([0.0, 5.0, -9.0, 1.0]), np.zeros(4), np.array([1.0, 1.0, 3.0, 0.1])
    )
    assert np.allclose(z, [0.0, 5.0, -3.0, 10.0])
    mask = tails.shock_mask(z, share=0.5)
    assert mask.tolist() == [False, True, False, True]
    # ties at the threshold are all kept
    assert tails.shock_mask(np.array([1.0, 2.0, 2.0, 0.0]), share=0.25).tolist() == [
        False,
        True,
        True,
        False,
    ]
    # a minimum count (two quarters for bank failures)
    assert tails.shock_mask(np.arange(10.0), share=0.05, minimum=2).sum() == 2


def test_per_date_means_and_es() -> None:
    dates = np.array([1, 1, 2, 3, 3])
    loss = np.array([1.0, 3.0, 5.0, 7.0, 9.0])
    keys, means = tails.per_date(loss, dates, np.array([True, True, False, False, True]))
    assert keys.tolist() == [1, 3]
    assert means.tolist() == [2.0, 9.0]
    assert tails.es(np.arange(100.0)) == pytest.approx(np.mean([95, 96, 97, 98, 99]))
    assert tails.es(np.array([4.0, 1.0])) == 4.0


def test_blocks_keep_runs_of_dates() -> None:
    rows = tails.block_indices(10, 4, 50, np.random.default_rng(0))
    assert rows.shape == (50, 10)
    assert rows.min() >= 0 and rows.max() <= 9
    # inside a block the dates follow each other
    assert np.all(np.diff(rows[:, :4], axis=1) == 1)
    assert tails.block_indices(3, 9, 2, np.random.default_rng(0)).tolist() == [[0, 1, 2], [0, 1, 2]]


@pytest.mark.parametrize("statistic", ["mean", "es5"])
def test_a_worse_tail_is_found_and_an_equal_one_is_not(statistic: tails.Statistic) -> None:
    rng = np.random.default_rng(1)
    champion = rng.exponential(1.0, 400)
    worse = champion * 1.5
    result = tails.compare(worse, champion, statistic, block=12, resamples=2000)
    assert result["relative"] == pytest.approx(0.5)
    assert result["p"] < 0.01
    same = tails.compare(champion, champion, statistic, block=12, resamples=2000)
    assert same["relative"] == 0.0 and same["p"] == 1.0
    noisy = champion * rng.uniform(0.9, 1.1, 400)
    small = tails.compare(noisy, champion, statistic, block=12, resamples=2000)
    assert small["low"] <= small["relative"] <= small["high"]
    assert abs(small["relative"]) < 0.1


def test_bad_inputs_are_refused() -> None:
    with pytest.raises(tails.TailError, match="positive"):
        tails.standardised(np.ones(2), np.zeros(2), np.array([1.0, 0.0]))
    with pytest.raises(tails.TailError, match="share"):
        tails.shock_mask(np.ones(3), share=0.0)
    with pytest.raises(tails.TailError, match="finite"):
        tails.shock_mask(np.array([np.nan]))
    with pytest.raises(tails.TailError, match="no sample"):
        tails.per_date(np.ones(2), np.ones(2), np.zeros(2, dtype=bool))
    with pytest.raises(tails.TailError, match="no losses"):
        tails.es(np.array([]))
    with pytest.raises(tails.TailError, match="at least one"):
        tails.block_indices(0, 1, 1, np.random.default_rng(0))
    with pytest.raises(tails.TailError, match="same dates"):
        tails.compare(np.ones(3), np.ones(4), "mean", block=2)
    with pytest.raises(tails.TailError, match="unknown statistic"):
        tails.compare(np.ones(3), np.ones(3), "median", block=2)  # type: ignore[arg-type]
    with pytest.raises(tails.TailError, match="must be positive"):
        tails.compare(np.ones(3), np.zeros(3), "mean", block=2)
