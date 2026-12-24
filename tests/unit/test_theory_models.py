"""Theory models: every specification names channels its panel has, and each link fits."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from prometheus.arena.v2.problems import Problem
from prometheus.selection import theorymodels as th

RECORDED = Path(__file__).resolve().parents[2] / "docs" / "model_selection" / "manifests" / "panels"


def _channels(panel: str) -> list[str]:
    entry = json.loads((RECORDED / f"{panel}.json").read_text(encoding="utf-8"))
    return [c["name"] for c in entry["channels"]]


def _problem(panel: str, classification: bool, n: int = 400, length: int = 10) -> Problem:
    rng = np.random.default_rng(3)
    names = tuple(_channels(panel))
    windows = rng.normal(size=(n, length, len(names)))
    for i, name in enumerate(names):
        if name.endswith(("_known", "_next")):
            windows[:, :, i] = (rng.random((n, length)) < 0.9).astype(float)
    signal = windows[:, -1, :3].sum(axis=1)
    if classification:
        target = (signal + rng.normal(size=n) > 1.0).astype(float)
    else:
        target = signal + rng.normal(scale=0.5, size=n)
    rows = np.arange(n)
    months = np.array([np.datetime64("2000-01", "M") + np.timedelta64(i, "M") for i in range(n)])
    return Problem(
        name=panel.lower(),
        title=panel,
        track="N",
        kind="classification" if classification else "regression",
        channel_names=names,
        scaled_channels=tuple(True for _ in names),
        windows=windows,
        static=np.zeros((n, 0)),
        target=target,
        series=rows % 2,
        series_names=("a", "b"),
        decision_month=months,
        target_month=months + np.timedelta64(1, "M"),
        train=rows[: n // 2],
        validation=rows[n // 2 : 3 * n // 4],
        test=rows[3 * n // 4 :],
        basic={},
        lookbacks=(length,),
    )


@pytest.mark.skipif(not RECORDED.exists(), reason="no panel manifests recorded")
@pytest.mark.parametrize("spec", th.SPECS, ids=lambda s: f"{s.panel}-{s.name}")
def test_every_specification_fits_its_panel(spec: th.Spec) -> None:
    names = _channels(spec.panel)
    assert {c for c, _ in spec.terms} <= set(names), spec.name
    problem = _problem(spec.panel, spec.link in ("logit", "probit"))
    found = th.fit(problem, spec)
    forecast = found.predict(problem.validation)
    assert forecast.shape == (len(problem.validation),) and np.isfinite(forecast).all()
    if problem.kind == "classification":
        assert np.all((forecast >= 0) & (forecast <= 1))
    assert np.isfinite(found.validation_loss)
    assert len(found.coefficients) == len(spec.terms) + (spec.link != "identity")


def test_the_debt_identity_has_no_parameter_and_lags_read_earlier_periods() -> None:
    problem = _problem("T10", False)
    spec = th.specs("T10")[0]
    found = th.fit(problem, spec)
    names = list(problem.channel_names)
    rows = problem.validation[:3]
    expected = (
        problem.windows[rows, -1, names.index("interest_growth_term")]
        - problem.windows[rows, -1, names.index("balance")]
    )
    assert np.allclose(found.predict(rows), expected)
    crisis = _problem("T09", True)
    x = th.design(crisis, th.specs("T09")[0], np.array([0]))
    credit = crisis.windows[0, :, _channels("T09").index("credit_growth")]
    assert np.allclose(x[0, :5], credit[::-1][:5])  # lags 0..4: the last five years, newest first


def test_mismatches_are_refused() -> None:
    problem = _problem("T02", False)
    with pytest.raises(ValueError, match="does not fit"):
        th.fit(problem, th.specs("T18")[0])
    with pytest.raises(ValueError, match="has no"):
        th.design(problem, th.specs("T05")[0], np.array([0]))
    deep = th.Spec("T02", "deep", "", (("change", 12),))
    with pytest.raises(ValueError, match="past the window"):
        th.design(problem, deep, np.array([0]))
    assert th.loss(problem, problem.validation, problem.target[problem.validation]) == 0.0
