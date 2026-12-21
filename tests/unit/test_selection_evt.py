"""GARCH(1,1)-EVT value at risk of PROTOCOL_ATLAS.md section 10.6."""

from __future__ import annotations

import numpy as np
import pytest

from prometheus.selection import evt


def _garch_t(
    n: int, seed: int, omega: float = 0.05, alpha: float = 0.08, beta: float = 0.9
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    nu = 5.0
    shocks = rng.standard_t(nu, n) / np.sqrt(nu / (nu - 2.0))
    out = np.empty(n)
    var = omega / (1.0 - alpha - beta)
    for t in range(n):
        out[t] = 0.02 + np.sqrt(var) * shocks[t]
        var = omega + alpha * (out[t] - 0.02) ** 2 + beta * var
    return out


def test_garch_parameters_are_recovered_and_tails_are_heavy() -> None:
    r = _garch_t(6000, seed=0)
    model = evt.fit(r, 0.95)
    assert model.alpha == pytest.approx(0.08, abs=0.03)
    assert model.beta == pytest.approx(0.9, abs=0.04)
    assert model.xi > 0.0  # Student-t tails: a positive GPD shape


def test_coverage_on_new_data_is_close_to_the_level() -> None:
    r = _garch_t(8000, seed=1)
    train, test = r[:5000], r[5000:]
    model = evt.fit(train, 0.95)
    q = evt.quantiles(model, r)
    ahead = q[len(train) - 1 : -1]
    for i, level in enumerate(evt.LEVELS):
        hits = float(np.mean(test < ahead[:, i]))
        assert hits == pytest.approx(level, abs=0.6 * level + 0.003)


def test_forecasts_at_t_ignore_later_returns() -> None:
    r = _garch_t(1200, seed=2)
    model = evt.fit(r[:1000], 0.90)
    first = evt.quantiles(model, r)
    changed = r.copy()
    changed[1100:] = -10.0
    second = evt.quantiles(model, changed)
    assert np.array_equal(first[:1100], second[:1100])
    assert not np.array_equal(first[1100:], second[1100:])


def test_residual_quantiles_join_at_the_threshold() -> None:
    model = evt.fit(_garch_t(4000, seed=3), 0.90)
    inside = evt.residual_quantile(model, 0.10)
    beyond = evt.residual_quantile(model, 0.0999999)
    assert beyond == pytest.approx(inside, abs=0.05)
    assert evt.residual_quantile(model, 0.01) < evt.residual_quantile(model, 0.05) < inside
    flat = evt.GarchEvt(**{**model.__dict__, "xi": 0.0})
    assert np.isfinite(evt.residual_quantile(flat, 0.01))


def test_missing_returns_move_the_variance_to_its_expectation() -> None:
    r = _garch_t(1500, seed=4)
    model = evt.fit(r[:1200], 0.95)
    gappy = r.copy()
    gappy[1300] = np.nan
    q = evt.quantiles(model, gappy)
    assert np.all(np.isfinite(q))
    var = evt._variances(
        gappy / model.scale, model.mu, model.omega, model.alpha, model.beta, model.start_variance
    )
    assert var[1301] == pytest.approx(model.omega + (model.alpha + model.beta) * var[1300])


def test_threshold_is_chosen_on_validation_and_pinball_is_right() -> None:
    r = _garch_t(3000, seed=5)
    model = evt.choose(r[:2000], r[2000:])
    assert model.threshold in evt.THRESHOLDS
    assert evt.pinball(np.array([1.0, -1.0]), np.zeros(2), 0.05) == pytest.approx(
        0.5 * (0.05 + 0.95)
    )


def test_bad_inputs_are_refused() -> None:
    with pytest.raises(evt.EvtError, match="at least 250"):
        evt.fit(np.zeros(100), 0.95)
    with pytest.raises(evt.EvtError, match="threshold"):
        evt.fit(np.ones(300), 0.8)
    with pytest.raises(evt.EvtError, match="do not vary"):
        evt.fit(np.ones(300), 0.95)
    model = evt.fit(_garch_t(1000, seed=6), 0.95)
    with pytest.raises(evt.EvtError, match="level"):
        evt.residual_quantile(model, 1.0)
