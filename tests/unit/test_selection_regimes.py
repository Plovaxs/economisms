"""Markov-switching autoregression of PROTOCOL_ATLAS.md section 10.3: recovery, causality, gaps."""

from __future__ import annotations

import numpy as np
import pytest

from prometheus.selection import regimes

TRUE = regimes.Params(
    intercepts=np.array([0.3, -1.0]),
    phi=np.array([0.5]),
    sigmas=np.array([0.5, 2.0]),
    transition=np.array([[0.97, 0.03], [0.10, 0.90]]),
)


def _simulate(params: regimes.Params, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    order = params.order
    y = np.zeros(n)
    states = np.zeros(n, dtype=int)
    state = 0
    for t in range(n):
        state = int(rng.random() < params.transition[state, 1])
        states[t] = state
        lags = y[max(t - order, 0) : t][::-1]
        level = float(lags @ params.phi[: len(lags)]) if order else 0.0
        y[t] = params.intercepts[state] + level + params.sigmas[state] * rng.standard_normal()
    return y, states


def test_known_parameters_are_recovered() -> None:
    y, states = _simulate(TRUE, 4000, seed=1)
    result = regimes.fit(y, 1)
    p = result.params
    assert np.allclose(p.intercepts, TRUE.intercepts, atol=0.15)
    assert np.allclose(p.phi, TRUE.phi, atol=0.05)
    assert np.allclose(p.sigmas, TRUE.sigmas, rtol=0.1)
    assert np.allclose(np.diag(p.transition), np.diag(TRUE.transition), atol=0.03)
    # the filtered stress probability tracks the true regime
    stress = regimes.run_filter(p, y).stress
    assert np.mean((stress > 0.5) == (states == 1)) > 0.9


def test_bic_chooses_the_true_order() -> None:
    params = regimes.Params(
        np.array([0.0, 0.5]), np.array([0.6, -0.3]), np.array([0.5, 1.5]), TRUE.transition
    )
    y, _ = _simulate(params, 3000, seed=2)
    chosen = regimes.select(y, max_order=3)
    assert chosen.params.order == 2
    assert chosen.observations == 3000 - 3


def test_the_filter_at_t_ignores_later_data() -> None:
    y, _ = _simulate(TRUE, 600, seed=3)
    before = regimes.run_filter(TRUE, y)
    changed = y.copy()
    changed[400:] = 50.0
    after = regimes.run_filter(TRUE, changed)
    assert np.array_equal(before.stress[:400], after.stress[:400])
    assert np.array_equal(before.forecast[:400], after.forecast[:400])
    assert not np.array_equal(before.stress[400:], after.stress[400:])


def test_one_step_forecast_matches_the_path() -> None:
    y, _ = _simulate(TRUE, 300, seed=4)
    run = regimes.run_filter(TRUE, y)
    t = 250
    path = regimes.forecast_path(TRUE, y[: t + 1], float(run.stress[t]), 3)
    assert path[0] == pytest.approx(run.forecast[t])
    # the long-run forecast approaches the unconditional mean
    far = regimes.forecast_path(TRUE, y[: t + 1], float(run.stress[t]), 400)[-1]
    pi = np.array([TRUE.transition[1, 0], TRUE.transition[0, 1]])
    pi /= pi.sum()
    assert far == pytest.approx(float(pi @ TRUE.intercepts) / (1 - TRUE.phi[0]), abs=1e-6)


def test_missing_periods_are_not_filled() -> None:
    y, _ = _simulate(TRUE, 2000, seed=5)
    gappy = y.copy()
    gappy[[300, 301, 1200]] = np.nan
    result = regimes.fit(gappy, 1)
    assert np.isfinite(result.loglik)
    assert result.observations == 2000 - 1 - 5  # three gaps remove five periods with lag 1
    run = regimes.run_filter(result.params, gappy)
    assert np.isnan(run.forecast[300]) and np.isnan(run.forecast[1200])
    assert np.isfinite(run.forecast[302])
    # through a gap the chain only moves: the probability is the prior pushed one step
    prior = np.array([1 - run.stress[299], run.stress[299]]) @ result.params.transition
    assert run.stress[300] == pytest.approx(prior[1])


def test_regime_one_is_the_stress_regime() -> None:
    flipped = regimes.Params(
        TRUE.intercepts[::-1].copy(),
        TRUE.phi,
        TRUE.sigmas[::-1].copy(),
        TRUE.transition[::-1, ::-1].copy(),
    )
    ordered = regimes._ordered(flipped)
    assert np.array_equal(ordered.sigmas, TRUE.sigmas)
    assert np.array_equal(ordered.transition, TRUE.transition)


def test_order_zero_works() -> None:
    params = regimes.Params(
        np.array([0.0, 0.0]), np.array([]), np.array([1.0, 3.0]), TRUE.transition
    )
    y, _ = _simulate(params, 1500, seed=6)
    result = regimes.fit(y, 0)
    assert result.params.order == 0
    assert result.params.sigmas[1] > 2 * result.params.sigmas[0]
    run = regimes.run_filter(result.params, y)
    assert np.all(np.isfinite(run.forecast))
    assert regimes.forecast_path(result.params, y, 0.5, 2).shape == (2,)


def test_bad_inputs_are_refused() -> None:
    with pytest.raises(regimes.RegimeError, match="one series"):
        regimes.fit(np.zeros((3, 3)), 1)
    with pytest.raises(regimes.RegimeError, match="order must be"):
        regimes.fit(np.zeros(100), 5)
    with pytest.raises(regimes.RegimeError, match="too few"):
        regimes.fit(np.arange(20.0), 1)
    with pytest.raises(regimes.RegimeError, match="max_order"):
        regimes.select(np.zeros(100), 7)
    with pytest.raises(regimes.RegimeError, match="horizon"):
        regimes.forecast_path(TRUE, np.ones(3), 0.5, 0)
    with pytest.raises(regimes.RegimeError, match="must be known"):
        regimes.forecast_path(TRUE, np.array([np.nan]), 0.5, 1)


def test_a_degenerate_chain_has_an_even_start() -> None:
    assert np.array_equal(regimes._stationary(np.eye(2)), [0.5, 0.5])
