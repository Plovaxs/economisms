"""Regime-gated models of PROTOCOL_ATLAS.md section 10.8."""

from __future__ import annotations

import numpy as np
import optuna
import pytest

from prometheus.selection import gated, regimes

RIDGE = {"alpha": 1e-3}
GBM = {"learning_rate": 0.1, "l2": 1.0, "rounds": 60, "leaves": 7, "min_leaf": 10}


def _two_worlds(n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """y = +2x in calm samples and -2x in stress samples; the gate says which is which."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 1))
    g = (rng.random(n) < 0.3).astype(float)
    y = np.where(g == 1.0, -2.0, 2.0) * x[:, 0] + 0.05 * rng.standard_normal(n)
    return x, y, g


@pytest.mark.parametrize(
    ("name", "params"), [("regime_gated_ridge", RIDGE), ("regime_gated_gbm", GBM)]
)
def test_each_expert_learns_its_own_regime(name: gated.Name, params: dict[str, float]) -> None:
    x, y, g = _two_worlds(1500, seed=0)
    model = gated.fit(name, params, x, y, g, seed=0)
    probe = np.array([[1.0]])
    calm = model.predict(probe, np.array([0.0]))[0]
    stress = model.predict(probe, np.array([1.0]))[0]
    assert calm == pytest.approx(2.0, abs=0.3)
    assert stress == pytest.approx(-2.0, abs=0.3)
    # a half-way gate averages the experts
    half = model.predict(probe, np.array([0.5]))[0]
    assert half == pytest.approx(0.5 * (calm + stress))
    assert model.parameters > 0


def test_a_gate_that_never_opens_uses_one_expert() -> None:
    x, y, _ = _two_worlds(300, seed=1)
    model = gated.fit("regime_gated_ridge", RIDGE, x, y, np.zeros(len(y)), seed=0)
    probe = np.array([[1.0], [-0.5]])
    assert np.allclose(model.predict(probe, np.zeros(2)), model.predict(probe, np.ones(2)))
    assert model.parameters == 2  # one ridge: coefficient and intercept


def test_the_gate_is_causal_and_fitted_on_training_periods_only() -> None:
    rng = np.random.default_rng(2)
    calm = rng.normal(0.0, 0.5, 300)
    wild = rng.normal(0.0, 3.0, 60)
    series = np.concatenate([calm, wild, calm[:140]])
    first = gated.gate(series, train_end=400)
    changed = series.copy()
    changed[400:] = 40.0
    second = gated.gate(changed, train_end=400)
    assert np.array_equal(first.stress[:400], second.stress[:400])
    for field in ("intercepts", "phi", "sigmas", "transition"):
        assert np.array_equal(getattr(first.fit.params, field), getattr(second.fit.params, field))
    assert first.stress[310:360].mean() > 0.8
    assert first.stress[:290].mean() < 0.2


def test_pooled_keeps_empty_periods_as_gaps() -> None:
    grid = np.arange(5)
    periods = np.array([0, 0, 1, 3, 3, 3])
    target = np.array([1.0, 3.0, 5.0, 1.0, 2.0, 3.0])
    out = gated.pooled(target, periods, grid)
    assert np.allclose(out[[0, 1, 3]], [2.0, 5.0, 2.0])
    assert np.isnan(out[2]) and np.isnan(out[4])


def test_space_draws_the_arena_ranges() -> None:
    def trial() -> optuna.Trial:
        return optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0)).ask()

    ridge = gated.space(trial(), "regime_gated_ridge", (12, 24))
    assert set(ridge) == {"lookback", "alpha"}
    gbm = gated.space(trial(), "regime_gated_gbm", (12,))
    assert set(gbm) == {"lookback", "learning_rate", "l2", "rounds", "leaves", "min_leaf"}


def test_bad_inputs_are_refused() -> None:
    x, y, g = _two_worlds(50, seed=3)
    with pytest.raises(gated.GateError, match="unknown model"):
        gated.fit("magic", RIDGE, x, y, g, seed=0)  # type: ignore[arg-type]
    with pytest.raises(gated.GateError, match="one row per sample"):
        gated.fit("regime_gated_ridge", RIDGE, x, y, g[:-1], seed=0)
    with pytest.raises(gated.GateError, match=r"\[0, 1\]"):
        gated.fit("regime_gated_ridge", RIDGE, x, y, g + 0.5, seed=0)
    with pytest.raises(gated.GateError, match="within the series"):
        gated.gate(np.zeros(10), 0)
    with pytest.raises(gated.GateError, match="finite"):
        gated.pooled(np.array([np.nan]), np.array([0]), np.arange(2))
    with pytest.raises(gated.GateError, match="on the grid"):
        gated.pooled(np.array([1.0]), np.array([7]), np.arange(2))
    with pytest.raises(gated.GateError, match="on the grid"):
        gated.pooled(np.array([1.0]), np.array([1]), np.array([0, 2]))


def test_gate_uses_the_regimes_model() -> None:
    rng = np.random.default_rng(4)
    series = rng.normal(0.0, 1.0, 200)
    result = gated.gate(series, 200, max_order=1)
    assert isinstance(result.fit, regimes.Fit)
    assert result.fit.params.order <= 1
    assert result.stress.shape == (200,)
