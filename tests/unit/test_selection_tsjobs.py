"""Track T univariate econometric jobs (AR, ARIMA, ETS) on a synthetic panel with gaps."""

from __future__ import annotations

import numpy as np
import pytest

from prometheus.arena.v2 import problems
from prometheus.selection import trackt
from prometheus.selection import tsjobs as ts
from tests.unit import regime_synthetic


def test_candidates_follow_the_arena() -> None:
    assert [c["p"] for c in ts.candidates("ar", "M", 6)] == [1, 2, 3, 4, 6]
    assert len(ts.candidates("arima", "Q", 3)) == 24
    assert [c["seasonal"] for c in ts.candidates("ets", "M", 3)] == [None, None, 12]
    assert [c["seasonal"] for c in ts.candidates("ets", "Q", 3)] == [None, None, 4]
    assert len(ts.candidates("ets", "A", 3)) == 2
    with pytest.raises(ts.SeriesJobError, match="unknown model"):
        ts.candidates("garch", "M", 3)


def test_ar_recovers_its_coefficients_and_skips_missing_lags() -> None:
    rng = np.random.default_rng(0)
    y = np.zeros(400)
    for t in range(1, 400):
        y[t] = 1.0 + 0.6 * y[t - 1] + rng.normal(scale=0.1)
    y[200] = np.nan
    made = ts.ar_forecasts(y, 300, 1)
    assert np.isnan(made[201]) and np.isfinite(made[202])
    assert made[250] == pytest.approx(1.0 + 0.6 * y[249], abs=0.05)
    with pytest.raises(ts.SeriesJobError, match="too few"):
        ts.ar_forecasts(y[:5], 5, 2)


def test_state_space_models_pass_over_missing_values() -> None:
    y = regime_synthetic.switching(300, 3)
    y[120] = np.nan
    for model, config in (
        ("arima", {"order": [1, 0, 0]}),
        ("ets", {"trend": False, "damped": False, "seasonal": None}),
    ):
        made = ts.forecasts(model, config, y, 200)
        assert made.shape == y.shape and np.isfinite(made[1:]).all()
    with pytest.raises(ts.SeriesJobError, match="too few training"):
        ts.state_space_forecasts("arima", {"order": [1, 0, 0]}, y, 10)


def test_on_grid_places_every_row() -> None:
    development = problems.development(regime_synthetic.panel())
    mine, y, where, train_stop = ts.on_grid(development, 0, "M")
    assert np.allclose(y[where], development.target[mine])
    assert 0 < train_stop < len(y)
    assert np.isnan(y).sum() == 1  # the missing month only; the split's gap is restored


@pytest.mark.parametrize("model", ts.MODELS)
def test_run_scores_every_validation_row(model: str) -> None:
    development = problems.development(regime_synthetic.panel())
    out = ts.run(development, model, "M")
    assert np.isfinite(out["validation_loss"])
    assert set(out["chosen"]) == {"s0", "s1"}  # s2 ends before validation
    assert out["candidates_tried"] == 2 * len(ts.candidates(model, "M", 3))


def test_a_series_where_nothing_fits_gets_its_training_mean() -> None:
    short = regime_synthetic.panel(lengths=(300, 25), start=("1990-02", "2003-10"))
    development = problems.development(short)  # s1: 15 training months
    out = ts.run(development, "arima", "M")  # 15 values: too few for a state-space fit
    assert out["chosen"]["s1"] is None and out["series_without_a_fit"] == 1
    assert out["fallback_rows"] >= 1


def test_run_refuses_the_test_part() -> None:
    with pytest.raises(ts.SeriesJobError, match="without its test part"):
        ts.run(regime_synthetic.panel(), "ar", "M")


def test_plan_and_execute(monkeypatch: pytest.MonkeyPatch) -> None:
    jobs = trackt.plan()["jobs"]
    univariate = {(j["panel"], j["model"]) for j in jobs if j["kind"] == "univariate"}
    assert ("T02", "arima") in univariate and ("T10", "ets") in univariate
    assert not {p for p, _ in univariate} & {"T09", "T11", "T13", "T15", "T16", "T18"}
    development = problems.development(regime_synthetic.panel())
    monkeypatch.setattr(trackt, "load", lambda panel: development)
    out = trackt.execute({"panel": "X", "kind": "univariate", "model": "ar", "frequency": "M"})
    assert np.isfinite(out["validation_loss"])
