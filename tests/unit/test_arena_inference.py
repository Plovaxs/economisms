"""The second-opinion statistics, checked against cases whose answer is known."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from prometheus.arena.inference import (
    block_bootstrap_means,
    diebold_mariano,
    holm_adjust,
    minimum_detectable_difference,
    model_confidence_set,
    newey_west_variance_of_mean,
)


def test_newey_west_without_lags_is_the_ordinary_variance_of_the_mean() -> None:
    values = np.random.default_rng(1).standard_normal(50)
    assert newey_west_variance_of_mean(values, 0) == pytest.approx(values.var() / 50)


def test_newey_west_with_one_lag_matches_the_hand_computation() -> None:
    values = np.array([1.0, 3.0, 2.0, 6.0])
    centred = values - 3.0
    gamma0 = float((centred**2).sum()) / 4
    gamma1 = float((centred[1:] * centred[:-1]).sum()) / 4
    assert newey_west_variance_of_mean(values, 1) == pytest.approx((gamma0 + gamma1) / 4)


def test_diebold_mariano_without_lags_is_the_one_sample_t_test() -> None:
    rng = np.random.default_rng(2)
    a, b = rng.random(80), rng.random(80)
    result = diebold_mariano(a, b, lag=0)
    reference = stats.ttest_1samp(a - b, 0.0)
    # ttest_1samp uses the n - 1 variance; DM with the HLN factor uses n and rescales: the same.
    assert result.statistic == pytest.approx(reference.statistic)
    assert result.p_value == pytest.approx(reference.pvalue)


def test_identical_forecasts_are_not_different() -> None:
    a = np.random.default_rng(3).random(30)
    assert diebold_mariano(a, a.copy(), lag=4).p_value == 1.0


def test_holm_adjustment_matches_a_worked_example() -> None:
    assert holm_adjust([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_block_bootstrap_with_the_whole_series_as_one_block_returns_the_mean() -> None:
    values = np.random.default_rng(4).random((20, 3))
    means = block_bootstrap_means(values, block=20, resamples=7, rng=np.random.default_rng(0))
    assert means == pytest.approx(np.tile(values.mean(axis=0), (7, 1)))


def test_block_bootstrap_spread_matches_the_analytic_error_for_independent_data() -> None:
    values = np.random.default_rng(5).standard_normal((400, 1))
    means = block_bootstrap_means(values, block=1, resamples=20_000, rng=np.random.default_rng(6))
    assert means.std() == pytest.approx(values.std() / 20.0, rel=0.03)
    assert means.mean() == pytest.approx(values.mean(), abs=0.003)


def test_block_bootstrap_equals_a_plain_loop_over_the_same_blocks() -> None:
    values = np.random.default_rng(7).random((23, 2))
    fast = block_bootstrap_means(values, block=5, resamples=11, rng=np.random.default_rng(8))
    starts = np.random.default_rng(8).integers(0, 23 - 5 + 1, size=(11, 5))
    slow = [np.concatenate([values[s : s + 5] for s in row])[:23].mean(axis=0) for row in starts]
    assert fast == pytest.approx(np.array(slow))


def test_confidence_set_keeps_only_a_clearly_better_model() -> None:
    rng = np.random.default_rng(9)
    base = rng.random((300, 1))
    losses = np.hstack([base, base + 0.5 + 0.1 * rng.random((300, 1)), base + 0.6])
    p = model_confidence_set(losses, block=12, resamples=2_000, rng=np.random.default_rng(1))
    assert p[0] == 1.0
    assert p[1] < 0.01 and p[2] < 0.01


def test_confidence_set_keeps_models_that_cannot_be_told_apart() -> None:
    losses = np.random.default_rng(10).random((200, 4))
    p = model_confidence_set(losses, block=6, resamples=2_000, rng=np.random.default_rng(2))
    assert max(p) == 1.0 and min(p) > 0.1


def test_minimum_detectable_difference_is_the_normal_approximation() -> None:
    assert minimum_detectable_difference(2.0, confidence=0.95) == pytest.approx(
        2.0 * (1.959964 + 0.841621), rel=1e-5
    )


@pytest.mark.parametrize("lag", [-1, 10])
def test_impossible_lags_are_refused(lag: int) -> None:
    with pytest.raises(ValueError, match="lag"):
        newey_west_variance_of_mean(np.arange(10.0), lag)
