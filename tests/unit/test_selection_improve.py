"""prometheus.selection.improve on synthetic data (PROTOCOL_IMPROVEMENT.md)."""

from __future__ import annotations

import numpy as np
import pytest

from prometheus.selection import improve


def test_combine_is_the_seedwise_mean_and_repeats_deterministic_forecasts() -> None:
    a = np.array([[1.0, 2.0], [3.0, 4.0]])
    b = np.array([[3.0, 2.0], [1.0, 0.0]])
    rule = np.array([2.0, 5.0])
    out = improve.combine([a, b, rule])
    assert out.shape == (2, 2)
    np.testing.assert_allclose(out, [[2.0, 3.0], [2.0, 3.0]])
    np.testing.assert_allclose(improve.combine([rule]), [[2.0, 5.0]])


def test_forecasts_that_do_not_match_are_refused() -> None:
    with pytest.raises(ValueError, match="seeds"):
        improve.combine([np.zeros((2, 3)), np.zeros((3, 3))])
    with pytest.raises(ValueError, match="samples"):
        improve.combine([np.zeros((2, 3)), np.zeros(4)])
    with pytest.raises(ValueError, match="nothing"):
        improve.combine([])


def test_shrink_ends_at_the_two_forecasts() -> None:
    champion = np.array([[1.0, 3.0]])
    rule = np.array([0.0, 0.0])
    np.testing.assert_allclose(improve.shrink(champion, rule, 0.0), [[0.0, 0.0]])
    np.testing.assert_allclose(improve.shrink(champion, rule, 1.0), champion)
    np.testing.assert_allclose(improve.shrink(champion, rule, 0.3), [[0.3, 0.9]])
    with pytest.raises(ValueError, match="weight"):
        improve.shrink(champion, rule, 1.5)


def _squared(target: np.ndarray):  # type: ignore[no-untyped-def]
    return lambda forecast: float(np.mean((forecast - target[None, :]) ** 2))


def test_the_weight_follows_the_better_forecast_and_ties_go_to_the_basic_rule() -> None:
    target = np.array([1.0, -1.0, 2.0, 0.5])
    rule = np.zeros(4)
    perfect = target[None, :].repeat(3, axis=0)
    useless = (-target)[None, :]  # every step away from the rule makes it worse
    assert improve.choose_weight(perfect, rule, _squared(target)) == 1.0
    assert improve.choose_weight(useless, rule, _squared(target)) == 0.0
    # the champion equals the basic rule: every weight ties, so the smallest wins
    assert improve.choose_weight(rule[None, :], rule, _squared(target)) == 0.0
    # half way: the minimum of the parabola is at 0.5
    assert improve.choose_weight((2 * target)[None, :], rule, _squared(target)) == 0.5
    assert improve.GRID == (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def test_date_turbulence_averages_per_period_and_skips_missing_values() -> None:
    turbulence = np.array([1.0, 3.0, np.nan, 4.0, 2.0])
    periods = np.array([7, 7, 8, 9, 5])
    known, values = improve.date_turbulence(turbulence, periods)
    np.testing.assert_array_equal(known, [5, 7, 9])
    np.testing.assert_allclose(values, [2.0, 2.0, 4.0])


def test_the_threshold_reads_training_dates_only() -> None:
    known = np.arange(10)
    values = np.arange(10, dtype=float)
    train = np.arange(5)
    limit = improve.threshold(known, values, train)
    assert limit == pytest.approx(np.quantile(np.arange(5.0), 0.8))
    changed = values.copy()
    changed[5:] = 1e6
    assert improve.threshold(known, changed, train) == limit
    with pytest.raises(ValueError, match="training"):
        improve.threshold(known, values, np.array([99]))


def test_the_switch_reads_only_periods_known_at_the_forecast_date() -> None:
    known = np.array([0, 1, 2, 4, 5])  # period 3 is a gap
    values = np.array([0.0, 5.0, 0.0, 5.0, 0.0])
    targets = np.array([0, 1, 2, 3, 4, 5, 6])
    mask = improve.switch_mask(targets, known, values, limit=1.0)
    # target 0: nothing known; 2 reads 1 (turbulent); 4 reads 2 (gap at 3, so the last before)
    np.testing.assert_array_equal(mask, [False, False, True, False, False, True, False])
    # a target's own period never moves its decision
    for t in range(len(targets)):
        changed = values.copy()
        changed[known == targets[t]] = 99.0
        assert improve.switch_mask(targets, known, changed, 1.0)[t] == mask[t]
    np.testing.assert_array_equal(
        improve.switch_mask(targets, known, values, 1.0, horizon=2),
        [False, False, False, True, False, False, True],
    )


def test_switch_takes_the_basic_rule_where_the_mask_says_so() -> None:
    champion = np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])
    rule = np.zeros(3)
    out = improve.switch(champion, rule, np.array([True, False, True]))
    np.testing.assert_allclose(out, [[0.0, 1.0, 0.0], [0.0, 2.0, 0.0]])


def test_primary_applies_holm_over_the_panels_with_each_panels_block() -> None:
    rng = np.random.default_rng(0)
    basic = 1.0 + rng.random(120)
    pairs = {
        "clearly_better": (0.5 * basic, basic, 12),
        "same": (basic.copy(), basic, 4),
        "noisy": (basic + rng.normal(0.0, 0.5, 120), basic, 1),
    }
    out = improve.primary(pairs, resamples=2000)
    assert set(out) == set(pairs)
    assert out["clearly_better"]["decision"] == "better"
    assert out["same"]["decision"] == "equivalent"
    assert out["noisy"]["decision"] == "inconclusive"
    for result in out.values():
        assert result["p_holm"] >= result["p_value"]
