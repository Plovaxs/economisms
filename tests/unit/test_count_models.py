"""T13's count models and the Poisson deviance, on the synthetic T13 panel."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from prometheus.arena.v2.problems import Problem
from prometheus.selection import countmodels as cm
from prometheus.selection import panels
from prometheus.selection.panels import core, cycle, macro, rates
from tests.unit import track_t_synthetic as synthetic


@pytest.fixture(scope="module")
def problem(tmp_path_factory: pytest.TempPathFactory) -> Problem:
    folder = tmp_path_factory.mktemp("t13")
    listing = {}
    for name, payload in {
        rates.H15_FILE: synthetic.h15_zip(),
        cycle.FDIC_FILE: synthetic.fdic_failures(),
        macro.UNEMPLOYMENT_FILE: synthetic.unemployment(),
    }.items():
        (folder / name).write_bytes(payload)
        listing[name] = {
            "sha256": hashlib.sha256(payload).hexdigest(),
            "fetched": "2016-02-11T00:00:00+00:00",
        }
    manifest = folder / "manifest.json"
    manifest.write_text(json.dumps({"files": listing}))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(core, "DATA_MANIFEST", manifest)
        return panels.build("T13", folder)[0].problem


def test_deviance_is_zero_when_exact_and_floors_zero_forecasts() -> None:
    y = np.array([0.0, 2.0, 5.0])
    assert cm.deviance(y, np.array([cm.MU_FLOOR, 2.0, 5.0])) == pytest.approx(2 * cm.MU_FLOOR / 3)
    floored = cm.deviance(np.array([3.0]), np.array([0.0]))
    assert np.isfinite(floored) and floored == cm.deviance(np.array([3.0]), np.array([cm.MU_FLOOR]))
    expected = 2 * (3 * np.log(3 / 1.5) - 1.5)
    assert cm.deviance(np.array([3.0]), np.array([1.5])) == pytest.approx(expected)


def test_features_use_log_counts(problem: Problem) -> None:
    x = cm.features(problem, problem.train[:5])
    assert x.shape[0] == 5 and np.isfinite(x).all()
    assert cm.is_count(problem)


@pytest.mark.parametrize("name", ["poisson", "negative_binomial"])
def test_glms_forecast_positive_means(problem: Problem, name: str) -> None:
    found = cm.fit(problem, name)
    mu = found.predict(problem.validation)
    assert np.all(mu > 0) and np.isfinite(found.validation_loss)
    if name == "negative_binomial":
        assert "alpha" in found.record


def test_lightgbm_and_its_search(problem: Problem) -> None:
    params = {"learning_rate": 0.1, "leaves": 4, "rounds": 40, "min_leaf": 5}
    params |= {"subsample": 0.9, "l2": 1.0}
    found = cm.fit(problem, "lightgbm_poisson", params, 0)
    assert np.all(found.predict(problem.validation) > 0)
    result = cm.search(problem, trials=2, random_trials=2, seeds=(0, 1))
    assert len(result["trials"]) == 2 and len(result["refits"]) == 2
    rules = cm.basic_deviances(problem)
    assert set(rules) == {"persistence", "expanding_mean", "mean_4"}
    with pytest.raises(ValueError, match="needs its settings"):
        cm.fit(problem, "lightgbm_poisson")
    with pytest.raises(ValueError, match="unknown count model"):
        cm.fit(problem, "hurdle")
