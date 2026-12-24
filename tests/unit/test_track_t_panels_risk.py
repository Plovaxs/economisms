"""Track T T16 (daily value at risk) and T17 (allocation) on a synthetic daily portfolio file."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from prometheus.arena.v2 import sources
from prometheus.selection.panels import allocation, core, risk
from tests.unit import track_t_synthetic as synthetic


@pytest.fixture(scope="module")
def arena(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("arena")
    payload, manifest = synthetic.french_daily()
    (folder / sources.DAILY_FILE).write_bytes(payload)
    (folder / sources.MANIFEST).write_bytes(manifest)
    return folder


def test_channels_use_only_past_returns() -> None:
    r = np.random.default_rng(0).normal(0.0, 1.0, 400)
    x = risk.channels(r)
    assert x.shape == (400, len(risk.T16_CHANNELS))
    assert np.isclose(x[30, 2], np.sqrt(np.mean(r[26:31] ** 2)))
    assert np.isclose(x[30, 6], np.sqrt(np.mean(np.minimum(r[9:31], 0.0) ** 2)))
    assert np.isnan(x[20, 4]) and np.isclose(x[21, 4], np.sqrt(np.mean(r[:22] ** 2)))
    expected = np.sqrt(0.94 * x[21, 4] ** 2 + 0.06 * r[22] ** 2)
    assert np.isclose(x[22, 4], expected)
    assert risk.lookahead({"a": (np.arange(400), r)}) == []
    leaky = risk.lookahead({"a": (np.arange(400), r)}, lambda y: np.column_stack([y - y.mean()]))
    assert leaky and "read later values" in leaky[0]
    assert np.isnan(risk.ewma_volatility(r[:5])).all()


def test_historical_quantile_reads_the_last_250_days() -> None:
    r = np.arange(300, dtype=float)
    got = risk.historical_quantile(r, np.array([100, 260]), 0.05)
    assert np.isnan(got[0]) and np.isclose(got[1], np.quantile(r[11:261], 0.05))


def test_t16_builds_one_split_by_day_for_all_portfolios(arena: Path, tmp_path: Path) -> None:
    problem, split, problems = risk.build_t16(arena)
    assert problems == [] and len(problem.series_names) == 15
    assert problem.max_lookback == risk.WINDOW and problem.target_channel == 0
    days = [
        set(problem.target_month[rows].tolist())
        for rows in (problem.train, problem.validation, problem.test)
    ]
    assert not (days[0] & days[1] or days[1] & days[2])
    assert str(problem.decision_month.min()) >= str(risk.START)
    assert np.all(problem.decision_month < problem.target_month)
    q01, q05 = problem.basic["riskmetrics_q01"], problem.basic["riskmetrics_q05"]
    assert np.all(q01 < q05) and np.all(q05 < 0)
    assert np.all(
        problem.basic["historical_simulation_q01"] <= problem.basic["historical_simulation_q05"]
    )
    entry = risk.record(tmp_path / "out", data_dir=arena)
    assert (tmp_path / "out" / "T16.json").exists() and entry["frequency"] == "D"
    assert entry["samples"]["train"] == len(problem.train)


def _store(folder: Path, rows: list[list[str]]) -> Path:
    import hashlib
    import json

    folder.mkdir()
    body = ("\n".join(",".join(r) for r in rows) + "\n").encode()
    (folder / sources.DAILY_FILE).write_bytes(body)
    (folder / sources.MANIFEST).write_text(
        json.dumps({sources.DAILY_FILE: hashlib.sha256(body).hexdigest()})
    )
    return folder


def test_t16_refuses_odd_portfolio_files(tmp_path: Path) -> None:
    payload, _ = synthetic.french_daily(days=60)
    rows = [line.split(",") for line in payload.decode().splitlines()]
    nodur, japan = rows[0].index("nodur"), rows[0].index("japan")
    crash = [list(r) for r in rows]
    crash[-1][nodur] = "-100.0000"
    with pytest.raises(core.DataError, match="-100%"):
        risk.read_portfolios(_store(tmp_path / "crash", crash))
    late = [list(r) for r in rows]
    for row in late[1:-3]:
        row[japan] = ""
    with pytest.raises(core.DataError, match="different days"):
        risk.read_portfolios(_store(tmp_path / "late", late))


def test_projection_and_mean_variance_weights() -> None:
    assert np.allclose(allocation.project(np.array([0.2, -0.1, 0.3])), [0.2, 0.0, 0.3])
    projected = allocation.project(np.array([0.9, 0.6, -0.2]))
    assert np.isclose(projected.sum(), 1.0) and np.allclose(projected, [0.65, 0.35, 0.0])
    # one asset, no correlation: w = mu / (gamma sigma^2), clipped to [0, 1]
    one = allocation.mean_variance_weights(np.array([0.01]), np.array([0.1]), np.eye(1))
    assert np.isclose(one[0], 0.01 / (5 * 0.01))
    assert allocation.mean_variance_weights(np.array([-0.01]), np.array([0.1]), np.eye(1))[0] == 0
    rich = allocation.mean_variance_weights(np.array([0.5, 0.4]), np.array([0.05, 0.05]), np.eye(2))
    assert np.isclose(rich.sum(), 1.0) and rich[0] > rich[1]
    with pytest.raises(core.DataError, match="positive volatilities"):
        allocation.mean_variance_weights(np.array([0.01]), np.array([0.0]), np.eye(1))
    with pytest.raises(core.DataError, match="did not converge"):
        allocation.mean_variance_weights(
            np.array([0.01, 0.012]),
            np.array([0.05, 0.06]),
            np.array([[1.0, 0.9], [0.9, 1.0]]),
            tolerance=0.0,
            max_steps=2,
        )


def test_evaluation_charges_turnover_and_scores_utility() -> None:
    weights = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    realised = np.array([[0.02, 0.0], [0.0, -0.01], [0.0, 0.03]])
    got = allocation.evaluate(weights, realised)
    net = np.array([0.02 - 0.001, -0.01 - 0.002, 0.03])
    assert np.isclose(got["mean_utility"], np.mean(net - 2.5 * net**2))
    assert np.isclose(got["mean_turnover"], 1.0)
    wealth = np.cumprod(1 + net)
    assert np.isclose(got["max_drawdown"], 1 - wealth[1] / wealth[0])
    assert allocation.evaluate(np.zeros((1, 2)), np.zeros((1, 2)))["sharpe_annualised"] == 0.0


def test_allocation_from_forecasts_and_benchmarks(arena: Path) -> None:
    months, names, excess = allocation.monthly_excess(arena)
    assert len(names) == 15 and str(months[0]) == "1990-07"
    rows = np.arange(allocation.CORRELATION_MONTHS - 1, len(months) - 1)
    mu, sigma = allocation.historical_forecasts(excess, rows)
    weights = allocation.allocate(mu, sigma, excess, rows)
    assert weights.shape == (len(rows), 15) and np.all(weights >= 0)
    assert np.all(weights.sum(axis=1) <= 1.0 + 1e-9)
    score = allocation.evaluate(weights, excess[rows + 1])
    assert np.isfinite(list(score.values())).all()
    entry = allocation.manifest(months, names)
    assert entry["samples"]["train"] == len(rows) and entry["split"]["first_decision"] == "1995-06"
    with pytest.raises(core.DataError, match="fewer than"):
        allocation.trailing_correlation(excess, 10)
    flat = excess.copy()
    flat[:, 0] = 0.0
    with pytest.raises(core.DataError, match="no variation"):
        allocation.trailing_correlation(flat, 70)


def test_t17_records_and_the_command_line_lists_the_other_tasks(
    arena: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from prometheus.selection import __main__ as entry
    from prometheus.selection import panels

    written = allocation.record(tmp_path / "out", data_dir=arena)
    assert (tmp_path / "out" / "T17.json").exists() and written["panel"] == "T17"
    assert allocation.record(tmp_path / "none", write=False, data_dir=arena) == written
    monkeypatch.setitem(
        panels.OTHERS, "T17", lambda write: allocation.record(tmp_path / "cli", write, arena)
    )
    assert entry.main(["panels", "T17", "--dry-run"]) == 0
    assert "T17 decision evaluation" in capsys.readouterr().out
    assert not (tmp_path / "cli").exists()
