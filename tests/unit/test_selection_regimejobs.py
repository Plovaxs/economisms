"""Track T regime jobs (PROTOCOL_ATLAS.md 10.3 and 10.8) on a synthetic regime-switching panel."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest

from prometheus.arena.v2 import problems
from prometheus.arena.v2.problems import Problem
from prometheus.selection import gated, trackt
from prometheus.selection import regimejobs as rj


def _switching(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    state, y = 0, np.zeros(n)
    for t in range(1, n):
        if rng.random() < (0.03 if state == 0 else 0.15):
            state = 1 - state
        y[t] = (
            (0.2 if state == 0 else -1.5)
            + 0.4 * y[t - 1]
            + rng.normal() * (0.5 if state == 0 else 2.0)
        )
    return y


def _panel(
    lengths: tuple[int, ...] = (300, 300, 40), gap: bool = True, start: str = "1990-02"
) -> Problem:
    """Series of monthly targets; the window's one channel holds the target's past values."""
    target, series, months = [], [], []
    for s, n in enumerate(lengths):
        y = _switching(n + 1, s)
        keep = np.ones(n, dtype=bool)
        if gap and s == 0:
            keep[150] = False  # a missing target period
        target.append(y[1:][keep])
        series.append(np.full(int(keep.sum()), s))
        months.append((np.datetime64(start, "M") + np.arange(n))[keep])
    y_all, s_all, m_all = (np.concatenate(a) for a in (target, series, months))
    n_rows = len(y_all)
    windows = np.zeros((n_rows, 3, 1))
    windows[:, -1, 0] = np.roll(y_all, 1)
    rows = np.arange(n_rows)
    cut_v, cut_t = np.datetime64("2005-01", "M"), np.datetime64("2010-01", "M")
    return Problem(
        name="synthetic",
        title="synthetic",
        track="N",
        kind="regression",
        channel_names=("past",),
        scaled_channels=(True,),
        windows=windows,
        static=np.zeros((n_rows, 0)),
        target=y_all,
        series=s_all,
        series_names=tuple(f"s{i}" for i in range(len(lengths))),
        decision_month=m_all - np.timedelta64(1, "M"),
        target_month=m_all,
        train=rows[m_all < cut_v],
        validation=rows[(m_all >= cut_v) & (m_all < cut_t)],
        test=rows[m_all >= cut_t],
        basic={},
        lookbacks=(1, 3),
        target_channel=0,
    )


def test_grid_and_positions() -> None:
    on = rj.grid(np.datetime64("2000-01", "M"), np.datetime64("2000-12", "M"), 3)
    assert list(on.astype(str)) == ["2000-01", "2000-04", "2000-07", "2000-10"]
    assert list(rj.position(on, on[[2, 0]])) == [2, 0]
    with pytest.raises(rj.RegimeJobError, match="off the panel's grid"):
        rj.position(on, np.array(["2000-02"], dtype="datetime64[M]"))
    with pytest.raises(rj.RegimeJobError, match="monthly, quarterly or annual"):
        rj.step_months("D")


def test_ms_ar_forecasts_every_row_and_falls_back_where_it_must() -> None:
    development = problems.development(_panel())
    forecast, record = rj.ms_ar(development, "M")
    rows = np.sort(np.concatenate([development.train, development.validation]))
    assert np.isfinite(forecast[rows]).all()
    assert record["series"]["s0"]["fitted"] and record["series"]["s1"]["fitted"]
    assert record["series"]["s2"] == {"fitted": False}  # 40 values: too short
    s2 = rows[development.series[rows] == 2]
    assert record["fallback_rows"] >= len(s2) + 1  # the short series and the gap's next sample
    own_mean = development.target[development.train][
        development.series[development.train] == 2
    ].mean()
    assert np.allclose(forecast[s2], own_mean)


def test_ms_ar_uses_no_later_data() -> None:
    """Changing a validation target changes no forecast made before it."""
    development = problems.development(_panel(gap=False))
    before, _ = rj.ms_ar(development, "M")
    later = development.validation[development.series[development.validation] == 0][-5]
    changed = development.target.copy()
    changed[later] += 50.0
    after, _ = rj.ms_ar(dataclasses.replace(development, target=changed), "M")
    month = development.target_month[later]
    earlier = (development.series == 0) & (development.target_month <= month)
    assert np.allclose(before[earlier], after[earlier])


def test_gates_are_probabilities_read_at_the_decision_date() -> None:
    development = problems.development(_panel())
    g, record = rj.gates(development, "M")
    rows = np.sort(np.concatenate([development.train, development.validation]))
    assert np.all((g[rows] >= 0) & (g[rows] <= 1))
    assert 0 <= record["order"] <= 4
    same_month = development.decision_month[rows] == development.decision_month[rows][0]
    assert np.unique(g[rows][same_month]).size == 1  # one gate value per decision date


def test_gate_refuses_a_pooled_target_too_short() -> None:
    development = problems.development(_panel(lengths=(60,), gap=False, start="2002-01"))
    with pytest.raises(rj.RegimeJobError, match="too short"):
        rj.gates(development, "M")


@pytest.mark.parametrize("model", ["ms_ar", "regime_gated_ridge", "regime_gated_gbm"])
def test_run_scores_on_validation(model: str) -> None:
    development = problems.development(_panel())
    out = rj.run(development, model, "M", trials=3)
    assert np.isfinite(out["validation_loss"])
    if model != "ms_ar":
        assert len(out["trials"]) == 3 and out["best"]["params"]["lookback"] in (1, 3)


def test_run_refuses_a_test_part_unknown_models_and_failed_searches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(rj.RegimeJobError, match="without its test part"):
        rj.run(_panel(), "ms_ar", "M", 1)
    development = problems.development(_panel())
    with pytest.raises(rj.RegimeJobError, match="unknown regime model"):
        rj.run(development, "ridge", "M", 1)

    def broken(*args: Any, **kwargs: Any) -> Any:
        raise ValueError("no")

    monkeypatch.setattr(gated, "fit", broken)
    with pytest.raises(rj.RegimeJobError, match="every trial failed"):
        rj.run(development, "regime_gated_ridge", "M", 2)


def test_the_plan_adds_regime_jobs_to_regression_panels_only() -> None:
    assert rj.applies({"frequency": "M"}) and rj.applies({"frequency": "A"})
    assert not rj.applies({"frequency": "M", "kind": "classification"})
    assert not rj.applies({"frequency": "D", "kind": "quantile"})
    jobs = trackt.plan()["jobs"]
    regime = {(j["panel"], j["model"]) for j in jobs if j["kind"] == "regime"}
    assert ("T02", "ms_ar") in regime and ("T19", "regime_gated_gbm") in regime
    assert not {p for p, _ in regime} & {"T08_cut", "T09", "T11", "T13", "T15", "T16", "T18"}


def test_execute_dispatches_regime_jobs(monkeypatch: pytest.MonkeyPatch) -> None:
    development = problems.development(_panel())
    monkeypatch.setattr(trackt, "load", lambda panel: development)
    out = trackt.execute({"panel": "X", "kind": "regime", "model": "ms_ar", "frequency": "M"})
    assert np.isfinite(out["validation_loss"])
