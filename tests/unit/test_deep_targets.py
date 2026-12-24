"""The arena's networks on count (T13) and quantile (T16) losses, on synthetic panels."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from prometheus.arena.v2 import sources
from prometheus.arena.v2.problems import Problem
from prometheus.selection import deeptargets as dt
from prometheus.selection.panels import risk
from tests.unit import track_t_synthetic as synthetic
from tests.unit.test_count_models import problem as count_problem  # noqa: F401  (fixture)

PARAMS = {
    "learning_rate": 3e-3,
    "weight_decay": 1e-5,
    "batch": 64,
    "optimizer": "adamw",
    "width": 16,
    "depth": 1,
    "dropout": 0.0,
    "activation": "relu",
    "n_qubits": 2,
    "q_layers": 1,
    "reupload": False,
    "entanglement": "ring",
}


@pytest.fixture(scope="module")
def quantile_problem(tmp_path_factory: pytest.TempPathFactory) -> Problem:
    folder = tmp_path_factory.mktemp("arena")
    payload, manifest = synthetic.french_daily(days=1500)
    (folder / sources.DAILY_FILE).write_bytes(payload)
    (folder / sources.MANIFEST).write_bytes(manifest)
    return risk.build_t16(folder)[0]


def test_the_network_list_leaves_out_deepar(count_problem: Problem) -> None:  # noqa: F811
    names = dt.networks_for(count_problem)
    assert "deepar" not in names and "lstm" in names and "hybrid_lstm" in names


@pytest.mark.parametrize("name", ["mlp", "lstm", "hybrid_mlp"])
def test_count_networks_forecast_positive_means(count_problem: Problem, name: str) -> None:  # noqa: F811
    torch.set_num_threads(1)
    lookback = count_problem.lookbacks[0]
    found = dt.fit(
        count_problem,
        name,
        PARAMS | {"lookback": lookback},
        0,
        target="count",
        max_epochs=3,
        patience=2,
    )
    mean = found.predict(count_problem.validation)
    assert np.all(mean > 0) and np.isfinite(found.validation_loss)
    assert found.record["stop"] in ("patience", "epoch_limit")
    again = dt.fit(
        count_problem,
        name,
        PARAMS | {"lookback": lookback},
        0,
        target="count",
        max_epochs=3,
        patience=2,
    )
    assert np.allclose(again.predict(count_problem.validation), mean)


def test_quantile_networks_and_the_classical_control(quantile_problem: Problem) -> None:
    torch.set_num_threads(1)
    params = PARAMS | {"lookback": 5}
    low = dt.fit(
        quantile_problem, "mlp", params, 0, target="quantile", level=0.01, max_epochs=2, patience=1
    )
    high = dt.fit(
        quantile_problem, "mlp", params, 0, target="quantile", level=0.05, max_epochs=2, patience=1
    )
    rows = quantile_problem.validation
    assert np.isfinite(low.validation_loss) and np.mean(low.predict(rows)) < np.mean(
        high.predict(rows)
    )
    control = dt.fit(
        quantile_problem,
        "hybrid_mlp",
        params,
        0,
        target="quantile",
        level=0.05,
        ablation="classical",
        max_epochs=1,
        patience=1,
    )
    assert np.isfinite(control.validation_loss)


def test_pinball_tensor_matches_the_numpy_loss() -> None:
    y, q = torch.tensor([1.0, -2.0, 0.5]), torch.tensor([0.0, 0.0, 0.5])
    from prometheus.selection import evt

    assert np.isclose(float(dt.pinball_tensor(y, q, 0.05)), evt.pinball(y.numpy(), q.numpy(), 0.05))


def test_refusals(count_problem: Problem) -> None:  # noqa: F811
    params = PARAMS | {"lookback": count_problem.lookbacks[0]}
    with pytest.raises(ValueError, match="not a network"):
        dt.fit(count_problem, "deepar", params, 0, target="count")
    with pytest.raises(ValueError, match="needs its level"):
        dt.fit(count_problem, "mlp", params, 0, target="quantile")
    with pytest.raises(ValueError, match="only a quantile"):
        dt.fit(count_problem, "mlp", params, 0, target="count", level=0.05)
    negative = replace(count_problem, target=count_problem.target - 1000.0)
    with pytest.raises(ValueError, match="cannot be negative"):
        dt.fit(negative, "mlp", params, 0, target="count")
    classified = replace(count_problem, kind="classification")
    with pytest.raises(ValueError, match="built as a regression"):
        dt.fit(classified, "mlp", params, 0, target="count")


def test_search_and_failures(count_problem: Problem, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    torch.set_num_threads(1)
    result = dt.search(
        count_problem,
        "mlp",
        target="count",
        trials=2,
        random_trials=2,
        seeds=(0, 1),
        max_epochs=2,
        patience=1,
    )
    assert len(result["trials"]) == 2 and [r["seed"] for r in result["refits"]] == [0, 1]
    monkeypatch.setattr(
        torch.nn.functional, "poisson_nll_loss", lambda *a, **k: torch.tensor(float("nan"))
    )
    diverged = dt.fit(
        count_problem,
        "mlp",
        PARAMS | {"lookback": count_problem.lookbacks[0]},
        0,
        target="count",
        max_epochs=2,
    )
    assert diverged.validation_loss == float("inf") and diverged.record["stop"] == "diverged"
    monkeypatch.setattr(dt, "fit", lambda *a, **k: dt.Fitted(lambda rows: rows, float("inf")))
    with pytest.raises(ValueError, match="every trial failed"):
        dt.search(count_problem, "mlp", target="count", trials=1, random_trials=1)
