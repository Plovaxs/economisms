"""The linear-skip transplant (PROTOCOL_ATLAS.md section 10.5) on a synthetic panel."""

from __future__ import annotations

import numpy as np
import optuna
import pytest

from prometheus.arena.v2 import models, problems
from prometheus.selection import graft
from prometheus.selection.panels import core
from prometheus.selection.panels.core import Channel, Series

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _panel(nonlinear: float = 0.6, n: int = 220, seed: int = 0) -> core.Panel:
    rng = np.random.default_rng(seed)
    series = []
    for name in ("a", "b", "c"):
        x = rng.normal(size=n)
        y = np.zeros(n)
        for t in range(1, n):
            signal = 0.4 * y[t - 1] + 0.8 * x[t - 1] + nonlinear * (x[t - 1] ** 2 - 1.0)
            y[t] = signal + 0.1 * rng.normal()
        periods = np.datetime64("2000-01", "M") + np.arange(n)
        series.append(Series(name, periods, np.column_stack([y, x]), y))
    return core.assemble(
        panel_id="TX",
        name="tx",
        title="synthetic",
        frequency="M",
        series=series,
        channels=(Channel("y", "R", "target"), Channel("x", "E", "driver")),
        target_channel=0,
        sources=(),
    )


def _mlp_params(problem: problems.Problem) -> dict[str, object]:
    trial = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=1)).ask()
    params = models.space(trial, problem, "mlp")
    params.update(
        lookback=6,
        width=32,
        depth=1,
        dropout=0.0,
        activation="tanh",
        learning_rate=3e-3,
        weight_decay=1e-6,
        batch=64,
        optimizer="adamw",
    )
    return params


def test_ridge_recovers_a_linear_relation() -> None:
    panel = _panel(nonlinear=0.0)
    problem = panel.problem
    data = problems.scaled(problem)
    ridge = graft.fit_ridge(problem, data, 6)
    assert len(ridge.losses) == 13 and ridge.penalty in graft.PENALTIES
    assert ridge.validation_loss == min(ridge.losses)
    assert ridge.validation_loss < 0.1  # the signal is linear in the window
    assert ridge.coefficients.shape == (6 * problem.n_channels,)
    view = graft.residual_view(problem, data, ridge)
    rows = problem.validation
    assert np.allclose(view.y[rows], data.y[rows] - ridge.predict(problem, data, rows), atol=1e-5)
    assert np.array_equal(view.x, data.x) and np.array_equal(view.scale, data.scale)


def test_ties_go_to_the_larger_penalty() -> None:
    panel = _panel()
    problem = panel.problem
    data = problems.scaled(problem)
    flat = problems.Scaled(np.zeros_like(data.x), data.static, data.y, data.center, data.scale)
    ridge = graft.fit_ridge(problem, flat, 6)  # no information: every penalty predicts the mean
    assert ridge.penalty == graft.PENALTIES[-1]


def test_graft_sums_the_ridge_and_the_residual_network() -> None:
    panel = _panel(nonlinear=0.8)
    problem = panel.problem
    data = problems.scaled(problem)
    params = _mlp_params(problem)
    grafted = graft.graft(problem, data, "mlp", params, max_epochs=40, patience=8, seeds=(0, 1))
    assert grafted.seeds == (0, 1) and len(grafted.records) == 2
    rows = problem.validation
    target = problem.target[rows]
    ridge_loss = np.mean((grafted.ridge_only(rows) - target) ** 2)
    graft_loss = np.mean((grafted.predict(rows) - target) ** 2)
    assert graft_loss < 0.9 * ridge_loss  # the network picks up the square the ridge cannot
    view = graft.residual_view(problem, data, grafted.ridge)
    deep = np.mean(
        [
            models.fit(problem, view, "mlp", params, seed=s, max_epochs=40, patience=8).predict(
                rows
            )
            for s in (0, 1)
        ],
        axis=0,
    )
    ridge_part = grafted.ridge.predict(problem, data, rows) * data.scale[rows]
    assert np.allclose(grafted.predict(rows), deep + ridge_part, atol=1e-6)
    assert np.allclose(
        grafted.ridge_only(rows),
        grafted.ridge.predict(problem, data, rows) * data.scale[rows] + data.center[rows],
    )


def test_refusals_and_donor_choice() -> None:
    panel = _panel()
    problem = panel.problem
    data = problems.scaled(problem)
    with pytest.raises(graft.GraftError, match="only a network"):
        graft.graft(problem, data, "ridge", {"lookback": 6}, max_epochs=1, patience=1)
    classification = problems.Problem(**{**problem.__dict__, "kind": "classification"})
    with pytest.raises(graft.GraftError, match="regression"):
        graft.fit_ridge(classification, data, 6)
    losses = {"gru": 0.5, "lstm": 0.4, "tcn": 0.4, "ridge": 0.1}
    assert graft.pick_donors(losses, ["gru", "lstm", "tcn", "mlp"]) == ["lstm", "tcn"]
    with pytest.raises(graft.GraftError, match="are needed"):
        graft.pick_donors(losses, ["gru"])
