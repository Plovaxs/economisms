"""T16's quantile models and coverage tests, on the synthetic daily portfolio file."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy import stats

from prometheus.arena.v2 import sources
from prometheus.arena.v2.problems import Problem
from prometheus.selection import quantilemodels as qm
from prometheus.selection.panels import risk
from tests.unit import track_t_synthetic as synthetic


@pytest.fixture(scope="module")
def problem(tmp_path_factory: pytest.TempPathFactory) -> Problem:
    folder = tmp_path_factory.mktemp("arena")
    payload, manifest = synthetic.french_daily(days=3000)
    (folder / sources.DAILY_FILE).write_bytes(payload)
    (folder / sources.MANIFEST).write_bytes(manifest)
    return risk.build_t16(folder)[0]


def test_kupiec_matches_its_formula_and_handles_the_edges() -> None:
    hits = np.zeros(200, dtype=bool)
    hits[:6] = True
    got = qm.kupiec(hits, 0.01)
    p, rate = 0.01, 6 / 200
    expected = -2 * (
        194 * np.log(1 - p) + 6 * np.log(p) - 194 * np.log(1 - rate) - 6 * np.log(rate)
    )
    assert np.isclose(got["lr_pof"], expected) and np.isclose(
        got["p_pof"], stats.chi2.sf(expected, 1)
    )
    assert qm.kupiec(np.zeros(50, dtype=bool), 0.05)["exceedances"] == 0.0
    assert np.isfinite(qm.kupiec(np.ones(5, dtype=bool), 0.05)["lr_pof"])


def test_christoffersen_rejects_clustered_exceedances() -> None:
    rng = np.random.default_rng(0)
    scattered = rng.random(2000) < 0.05
    clustered = np.zeros(2000, dtype=bool)
    clustered[500:600] = True
    assert qm.christoffersen(scattered, 0.05)["p_ind"] > 0.01
    tight = qm.christoffersen(clustered, 0.05)
    assert tight["p_ind"] < 1e-6 and tight["lr_cc"] >= tight["lr_ind"]
    assert qm.christoffersen(np.zeros(10, dtype=bool), 0.05)["lr_ind"] == 0.0


def test_coverage_reports_each_level_and_portfolio() -> None:
    y = np.array([-3.0, 0.5, -0.2, 1.0, -2.5, 0.1])
    q = np.array([[-2.0, -1.0]] * 6)
    got = qm.coverage(y, q, np.array([0, 0, 0, 1, 1, 1]), np.arange(6))
    assert got["q0.01"]["pooled_rate"] == 2 / 6 and set(got["q0.05"]["per_series"]) == {"0", "1"}
    assert np.isclose(got["q0.01"]["pinball"], qm.pinball(y, q[:, 0], 0.01))


@pytest.mark.parametrize("name", ["fhs_garch", "garch_evt"])
def test_garch_models_forecast_from_past_returns_only(problem: Problem, name: str) -> None:
    found = qm.fit(problem, name)
    rows = problem.validation[:50]
    q = found.predict(rows)
    assert q.shape == (50, 2) and np.all(q[:, 0] < q[:, 1]) and np.isfinite(found.validation_loss)
    assert set(found.record["fits"]) == set(problem.series_names)
    # a different last day changes no earlier forecast
    days, r = problem.values[0]
    later = dict(problem.values)
    changed = r.copy()
    changed[-1] = -50.0
    later[0] = (days, changed)
    again = qm.fit(replace(problem, values=later), name)
    assert np.allclose(again.predict(rows), q)


def test_quantile_regression_and_lightgbm(problem: Problem) -> None:
    linear = qm.fit(problem, "quantile_regression")
    q = linear.predict(problem.validation)
    assert np.all(q[:, 0] <= q[:, 1]) and np.isfinite(linear.validation_loss)
    params = {"learning_rate": 0.1, "leaves": 8, "rounds": 60, "min_leaf": 50}
    params |= {"subsample": 0.8, "colsample": 0.8}
    boosted = qm.fit(problem, "lightgbm_quantile", params, 0)
    assert np.all(np.diff(boosted.predict(problem.validation), axis=1) >= 0)
    assert len(boosted.record["rounds"]) == 2
    result = qm.search(problem, trials=2, random_trials=2, seeds=(0, 1))
    assert len(result["trials"]) == 2 and [r["seed"] for r in result["refits"]] == [0, 1]


def test_basic_rules_and_errors(problem: Problem) -> None:
    rules = qm.basic_quantiles(problem)
    assert rules["riskmetrics"].shape == (len(problem.target), 2)
    assert qm.loss(problem.target, rules["historical_simulation"]) > 0
    with pytest.raises(ValueError, match="needs its settings"):
        qm.fit(problem, "lightgbm_quantile")
    with pytest.raises(ValueError, match="unknown quantile model"):
        qm.fit(problem, "caviar")
