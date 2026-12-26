"""The second arena's models one by one: every classical learner on both kinds of problem, the
econometric recursions, the circuit-only models, the verification drivers, and the refusals each
module owes a caller who asks for something it cannot do."""

from __future__ import annotations

import math
import sys
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from prometheus.arena.v2 import (
    circuits,
    classical,
    measures,
    networks,
    problems,
    quantum_only,
    statistics,
    training,
    verification,
)

optuna = pytest.importorskip("optuna")
pytest.importorskip("statsmodels")
pytest.importorskip("arch")

from prometheus.arena.v2 import econometric, models, study  # noqa: E402


@pytest.fixture(autouse=True)
def one_thread() -> Iterator[None]:
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.fixture(scope="module")
def control() -> problems.Problem:
    return verification.control_problem("linear", series=2, months=380)


def _draw(problem: problems.Problem, name: str) -> dict[str, Any]:
    trial = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=1)).ask()
    params = models.space(trial, problem, name)
    for key in ("rounds", "trees"):
        if key in params:
            params[key] = min(int(params[key]), 20)
    return params


# the classical learners ----------------------------------------------------------------------


@pytest.mark.parametrize("classification", [False, True])
@pytest.mark.parametrize("name", classical.MODELS)
def test_every_classical_learner_fits_and_predicts(
    name: str, classification: bool, control: problems.Problem, monkeypatch: pytest.MonkeyPatch
) -> None:
    for library in {"xgboost": "xgboost", "lightgbm": "lightgbm", "catboost": "catboost"}.get(
        name, ""
    ).split():
        pytest.importorskip(library)
    monkeypatch.setattr(classical, "BOOSTING_ROUNDS", 40)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 6))
    score = x[:, 0] + 0.5 * rng.normal(size=200)
    y = (score > 0).astype(float) if classification else score
    fitted = classical.fit(
        name,
        _draw(control, name),
        classical.Sample(x[:150], y[:150]),
        classical.Sample(x[150:], y[150:]),
        classification=classification,
        seed=0,
    )
    out = np.asarray(fitted.predict(x[150:]))
    assert out.shape == (50,) and np.isfinite(out).all() and fitted.parameters > 0
    if classification:
        assert out.min() >= 0.0 and out.max() <= 1.0


def test_a_kernel_model_learns_from_a_subsample_when_the_sample_is_large(
    control: problems.Problem, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(classical, "SUBSAMPLE", 40)
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(200, 4)), rng.normal(size=200)
    sample = classical.Sample(x, y)
    for name in ("svr", "kernel_ridge"):
        fitted = classical.fit(
            name, _draw(control, name), sample, sample, classification=False, seed=0
        )
        assert fitted.parameters <= 40


def test_an_unknown_classical_learner_is_refused() -> None:
    sample = classical.Sample(np.zeros((4, 2)), np.zeros(4))
    with pytest.raises(ValueError, match="unknown model"):
        classical.fit("nothing", {}, sample, sample, classification=False, seed=0)


# the circuit-only models ----------------------------------------------------------------------


def test_the_four_components_are_padded_when_a_problem_has_fewer_inputs(
    control: problems.Problem,
) -> None:
    data = problems.scaled(control)
    scores = quantum_only.components(control, data, 1)  # one step of two channels: two inputs
    assert scores.shape == (len(control.target), quantum_only.COMPONENTS)
    assert np.all(scores[:, 2:] == 0.0) and scores[:, :2].std() > 0.0
    wide = quantum_only.components(control, data, 12)
    assert wide.shape[1] == quantum_only.COMPONENTS and wide[control.train].std(axis=0).max() < 1.01


@pytest.mark.parametrize("classification", [False, True])
def test_the_quantum_kernel_clips_probabilities_and_subsamples(
    classification: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(quantum_only, "SUBSAMPLE", 30)
    rng = np.random.default_rng(2)
    x = rng.normal(size=(90, 4))
    y = (x[:, 0] > 0).astype(float) if classification else x[:, 0]
    fitted = quantum_only.quantum_kernel(
        {"width": 0.5, "alpha": 0.1}, classical.Sample(x, y), classification=classification, seed=0
    )
    out = fitted.predict(x[:10])
    assert fitted.parameters == 30 and out.shape == (10,)
    if classification:
        assert out.min() >= 0.0 and out.max() <= 1.0
    assert np.allclose(quantum_only.fidelity(x[:5], x[:5], 0.5).diagonal(), 1.0, atol=1e-5)


# the econometric models ----------------------------------------------------------------------


@pytest.mark.parametrize("name", ["ets", "ar", "arima", "sarima", "var", "arimax"])
def test_an_econometric_model_selects_a_setting_and_forecasts_from_the_past(
    name: str, control: problems.Problem, monkeypatch: pytest.MonkeyPatch
) -> None:
    every = econometric.candidates
    monkeypatch.setattr(econometric, "candidates", lambda problem, model: every(problem, model)[:2])
    development = problems.development(control)
    data = problems.scaled(development)
    chosen, kept, tried = econometric.select(development, data, name, series=[0])
    mine = development.series[development.validation] == 0
    assert len(chosen) == 1 and np.isfinite(kept[mine]).all() and tried
    full = problems.scaled(control)
    rows = control.test[control.series[control.test] == 0][:10]
    forecast = econometric.forecast(control, full, name, chosen[0], 0, rows)
    assert forecast.shape == (10,) and np.isfinite(forecast).all()
    # changing a value after the last decision month changes no forecast
    moved = control.windows.copy()
    later = control.decision_month > control.decision_month[rows].max()
    moved[later] += 100.0
    again = econometric.forecast(replace(control, windows=moved), full, name, chosen[0], 0, rows)
    assert np.allclose(forecast, again)


def test_each_problem_has_the_econometric_models_the_protocol_lists(
    control: problems.Problem,
) -> None:
    base = ("ets", "ar", "arima")
    volatility = ("garch", "egarch", "gjr_garch", "har_rv")
    expected = {
        "n1_inflation": (*base, "sarima"),
        "e_inflation": (*base, "sarima"),
        "n2_volatility": (*base, *volatility),
        "e_volatility": (*base, "arimax", "var", *volatility),
        "e_market_return": (*base, "arimax", "var"),
        "n3_return": base,
    }
    for name, models_ in expected.items():
        assert econometric.models_for(replace(control, name=name)) == models_
    classification = replace(control, kind="classification")
    assert econometric.models_for(classification) == ("logit", "probit")
    seasonal = [c for c in econometric.candidates(replace(control, name="n1_inflation"), "ets")]
    assert {"trend": False, "damped": False, "seasonal": 12} in seasonal
    assert len(econometric.candidates(control, "ets")) == 2


def test_the_candidates_of_every_model_are_listed_and_an_unknown_one_is_refused(
    control: problems.Problem,
) -> None:
    for name in ("ets", "ar", "arima", "arimax", "sarima", "var", "garch", "har_rv", "logit"):
        assert econometric.candidates(control, name)
    with pytest.raises(ValueError, match="unknown model"):
        econometric.candidates(control, "nothing")
    data = problems.scaled(control)
    with pytest.raises(ValueError, match="unknown model"):
        econometric.forecast(control, data, "nothing", {}, 0, control.test[:3])


def test_a_forecast_for_rows_that_do_not_belong_to_the_series_is_refused(
    control: problems.Problem,
) -> None:
    other = replace(control, target=control.target + 1.0)
    with pytest.raises(ValueError, match="do not match"):
        econometric.forecast(other, problems.scaled(other), "ar", {"p": 1}, 0, control.test[:3])


def test_a_series_that_no_candidate_fits_is_reported(
    control: problems.Problem, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_: Any, **__: Any) -> np.ndarray:
        raise ValueError("does not fit")

    monkeypatch.setattr(econometric, "forecast", broken)
    development = problems.development(control)
    with pytest.raises(ValueError, match="no candidate fits series 0"):
        econometric.select(development, problems.scaled(development), "ar", series=[0])


@pytest.fixture(scope="module")
def with_daily(control: problems.Problem) -> problems.Problem:
    rng = np.random.default_rng(3)
    days = np.arange(np.datetime64("1980-01-01"), np.datetime64("2011-09-01"))
    days = days[(days.astype(int) + 4) % 7 < 5]
    returns = 0.01 * rng.standard_t(6, size=len(days))
    return replace(control, daily={0: (days, returns), 1: (days, returns)})


@pytest.mark.parametrize("name", ["garch", "egarch", "gjr_garch", "har_rv"])
def test_a_volatility_model_forecasts_a_month_from_the_daily_returns_before_it(
    name: str, with_daily: problems.Problem
) -> None:
    development = problems.development(with_daily)
    data = problems.scaled(development)
    chosen, kept, _ = econometric.select(development, data, name, series=[0])
    full = problems.scaled(with_daily)
    rows = with_daily.test[with_daily.series[with_daily.test] == 0][:8]
    forecast = econometric.forecast(with_daily, full, name, chosen[0], 0, rows)
    assert forecast.shape == (8,) and np.isfinite(forecast).all()
    assert np.isfinite(kept[development.series[development.validation] == 0]).all()


def test_the_garch_recursion_is_the_one_written_in_the_protocol() -> None:
    returns = np.array([1.0, -2.0, 0.5])
    params = {"mu": 0.0, "omega": 0.1, "alpha[1]": 0.2, "beta[1]": 0.7, "gamma[1]": 0.1}
    garch = econometric.garch_variances("garch", params, returns, 1.5)
    assert garch[0] == 1.5
    assert garch[1] == pytest.approx(0.1 + 0.2 * 1.0 + 0.7 * 1.5)
    gjr = econometric.garch_variances("gjr_garch", params, returns, 1.5)
    assert gjr[2] == pytest.approx(0.1 + (0.2 + 0.1) * 4.0 + 0.7 * gjr[1])  # a loss weighs more
    egarch = econometric.garch_variances(
        "egarch",
        {"mu": 0.0, "omega": 0.0, "alpha[1]": 0.1, "beta[1]": 0.9, "gamma[1]": 0.0},
        returns,
        1.0,
    )
    assert np.all(egarch > 0.0)
    horizon = econometric.garch_horizon("garch", params, np.array([1.0, 2.0]), 5)
    assert horizon.shape == (2,) and horizon[1] > horizon[0] > 5 * 0.1
    egarch_params = {"omega": 0.0, "alpha[1]": 0.1, "beta[1]": 0.9, "gamma[1]": 0.0, "nu": 6.0}
    assert np.all(econometric.garch_horizon("egarch", egarch_params, np.array([1.0]), 5) > 0.0)


# the verification drivers --------------------------------------------------------------------


def test_the_circuit_agrees_with_pennylane_gate_by_gate_and_by_template() -> None:
    pytest.importorskip("pennylane")
    result = verification.circuit_against_pennylane(draws=1)
    assert result["cases"] == 72 and result["max_abs_difference_gates"] < 1e-9
    assert result["max_abs_difference_templates"] < 1e-9 and result["max_abs_norm_error"] < 1e-9
    assert result["max_expectation_beyond_one"] <= 1e-9
    angles = np.array([0.3, -0.7])
    weights = np.random.default_rng(0).uniform(0, 6, size=(2, 2, 3))
    state = circuits.final_state(
        torch.from_numpy(angles[None]),
        torch.from_numpy(weights),
        reupload=False,
        entanglement="ring",
    )
    ours = circuits.z_expectations(state).numpy()[0]
    assert np.allclose(ours, verification.pennylane_template(angles, weights), atol=1e-10)


class _SameProcess:
    def __init__(self, *_: Any, **__: Any) -> None: ...

    def __enter__(self) -> _SameProcess:
        return self

    def __exit__(self, *_: Any) -> None: ...

    def map(self, function: Any, jobs: Any) -> Iterator[Any]:
        return (function(job) for job in jobs)


def test_the_positive_controls_are_run_one_job_a_model(monkeypatch: pytest.MonkeyPatch) -> None:
    small = verification.control_problem
    monkeypatch.setattr(verification, "ProcessPoolExecutor", _SameProcess)
    monkeypatch.setattr(
        verification, "control_problem", lambda kind: small(kind, series=2, months=380)
    )
    monkeypatch.setattr(verification, "CONTROLS", ("linear",))
    monkeypatch.setattr(networks, "DEEP", ("mlp",))
    monkeypatch.setattr(networks, "HYBRIDS", ("hybrid_mlp",))
    rows = verification.controls(workers=1)
    assert [r["model"] for r in rows] == ["ridge", "xgboost", "mlp", "hybrid_mlp"]
    assert all(r["control"] == "linear" and math.isfinite(r["validation_loss"]) for r in rows)
    assert all(r["oracle_loss"] > 0.0 for r in rows)


def test_the_verification_report_is_written_from_its_parts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(verification, "circuit_against_pennylane", lambda: {"cases": 1})
    monkeypatch.setattr(verification, "parameter_shift", lambda: {"max_abs_difference": 0.0})
    monkeypatch.setattr(verification, "gradient_check", lambda name: 1e-10)
    monkeypatch.setattr(verification, "memorise", lambda name: {"before": 1.0, "after": 0.0})
    monkeypatch.setattr(verification, "controls", lambda: [{"control": "linear"}])
    monkeypatch.setattr(verification, "NETWORKS", ("mlp", "gru"))
    monkeypatch.setattr(study, "OUTPUT", tmp_path)
    verification.main()
    written = (tmp_path / "results" / "verification.json").read_text(encoding="utf-8")
    assert '"gradient_check"' in written and '"controls"' in written
    assert "written" in capsys.readouterr().out


# the refusals each module owes ---------------------------------------------------------------


def test_a_circuit_is_refused_what_it_cannot_run(control: problems.Problem) -> None:
    assert circuits.cnot_pairs(1, "ring", 0) == []
    with pytest.raises(ValueError, match="unknown entanglement"):
        circuits.cnot_pairs(4, "star", 0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="weights must be"):
        circuits.final_state(
            torch.zeros(2, 4), torch.zeros(1, 3, 3), reupload=False, entanglement="ring"
        )


def test_a_loss_needs_one_forecast_a_sample_and_two_series_must_be_as_long(
    control: problems.Problem,
) -> None:
    data = problems.scaled(control)
    with pytest.raises(ValueError, match="one forecast a sample"):
        measures.losses(control, data, control.test, np.zeros(len(control.test) - 1))
    with pytest.raises(ValueError, match="equally long"):
        statistics.compare(np.zeros(5), np.zeros(6))


def test_compare_refuses_inputs_with_no_defined_answer() -> None:
    ones = np.ones(24)
    with pytest.raises(ValueError, match="two months"):
        statistics.compare(np.ones(1), np.ones(1))
    with pytest.raises(ValueError, match="two months"):
        statistics.compare(np.ones(0), np.ones(0))
    for bad in (np.nan, np.inf):
        broken = ones.copy()
        broken[3] = bad
        with pytest.raises(ValueError, match="missing or infinite"):
            statistics.compare(broken, ones)
        with pytest.raises(ValueError, match="missing or infinite"):
            statistics.compare(ones, broken)
    with pytest.raises(ValueError, match="zero"):
        statistics.compare(ones, np.zeros(24))
    # the guards leave valid inputs alone: a model with a zero loss is fine
    assert statistics.compare(np.zeros(24), ones, resamples=200)["relative_difference"] == -1.0


def test_a_window_longer_than_the_problem_has_is_refused(control: problems.Problem) -> None:
    data = problems.scaled(control)
    with pytest.raises(ValueError, match="no window of"):
        training.take(control, data, control.train, 999)


def test_a_network_that_needs_the_target_history_is_refused_a_problem_without_it() -> None:
    shape = networks.Shape(lookback=12, channels=3, static=2, target_channel=None)
    for name in ("deepar", "nhits", "nbeats"):
        with pytest.raises(ValueError, match="past values of the target"):
            networks.build(name, shape, verification.BASE)
    with pytest.raises(ValueError, match="unknown encoder"):
        networks.encoder("nothing", verification.SHAPE, verification.BASE)


def test_a_patch_is_shortened_until_it_divides_the_window() -> None:
    shape = networks.Shape(lookback=7, channels=2, static=0, target_channel=0)
    model = networks.build("patchtst", shape, verification.BASE | {"patch": 3})
    out = model(torch.zeros(3, 7, 2), torch.zeros(3, 0))
    assert out.shape == (3,)


def test_an_unknown_model_has_no_search_space(control: problems.Problem) -> None:
    trial = optuna.create_study().ask()
    with pytest.raises(ValueError, match="unknown model"):
        models.space(trial, control, "nothing")


# training ------------------------------------------------------------------------------------


def _splits(control: problems.Problem) -> tuple[training.Split, training.Split]:
    data = problems.scaled(control)
    return (
        training.take(control, data, control.train, 12),
        training.take(control, data, control.validation, 12),
    )


def _mlp(activation: str = "tanh") -> networks.Network:
    shape = networks.Shape(lookback=12, channels=2, static=0, target_channel=0)
    return networks.build("mlp", shape, verification.BASE | {"activation": activation})


def test_training_stops_when_the_loss_is_not_finite(control: problems.Problem) -> None:
    train, validation = _splits(control)
    settings = training.Settings(learning_rate=1e30, max_epochs=6, patience=3)
    run = training.fit(
        lambda: _mlp("relu"), train, validation, settings, classification=False, seed=0
    )
    assert run.stop == "diverged" and run.epochs < 6


def test_training_stops_when_the_validation_loss_stops_improving(control: problems.Problem) -> None:
    train, validation = _splits(control)
    settings = training.Settings(learning_rate=0.5, max_epochs=40, patience=1)
    run = training.fit(_mlp, train, validation, settings, classification=False, seed=0)
    assert run.stop == "patience" and run.epochs < 40 and run.best_epoch >= 1


def test_the_diagnostics_count_dead_rectifiers_and_saturated_units(
    control: problems.Problem,
) -> None:
    train, validation = _splits(control)
    run = training.fit(
        lambda: _mlp("relu"),
        train,
        validation,
        training.Settings(max_epochs=3),
        classification=False,
        seed=0,
    )
    found = training.diagnostics(run.model, validation, classification=False)
    assert 0.0 <= found["dead_relu_fraction"] <= 1.0 and found["residual_p95"] >= 0.0
    tanh = training.fit(
        _mlp, train, validation, training.Settings(max_epochs=2), classification=False, seed=0
    )
    assert "dead_relu_fraction" not in training.diagnostics(
        tanh.model, validation, classification=False
    )


# the search, when trials fail ------------------------------------------------------------------


def test_a_search_in_which_every_trial_fails_says_so(
    control: problems.Problem, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(problems, "build", lambda name: control)

    def broken(*_: Any, **__: Any) -> models.Outcome:
        raise ValueError("this setting cannot be fitted")

    monkeypatch.setattr(models, "fit", broken)
    with pytest.raises(ValueError, match="every trial failed"):
        study.search("control", "ridge", trials=2, directory=tmp_path)
    monkeypatch.setattr(
        models, "fit", lambda *a, **k: models.Outcome(lambda rows: np.full(len(rows), np.nan), 1)
    )
    with pytest.raises(ValueError, match="every trial failed"):
        study.search("control", "ridge", trials=2, directory=tmp_path)


def test_a_failed_trial_is_recorded_and_the_search_goes_on(
    control: problems.Problem, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(problems, "build", lambda name: control)
    real, calls = models.fit, []

    def first_fails(*args: Any, **kwargs: Any) -> models.Outcome:
        calls.append(1)
        if len(calls) == 1:
            raise FloatingPointError("overflow")
        return real(*args, **kwargs)

    monkeypatch.setattr(models, "fit", first_fails)
    chosen = study.search("control", "ridge", trials=3, directory=tmp_path)
    assert "FloatingPointError" in chosen["trials"][0]["error"]
    assert chosen["B"]["trial"] in (1, 2)


def test_a_job_that_fails_reports_the_error_instead_of_stopping_the_run() -> None:
    seconds, error = study.run_job("search", "n9_nothing", "ridge", 2, 3)
    assert seconds >= 0.0 and "unknown problem" in error


def test_a_system_without_the_resource_module_reports_no_peak_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert study._peak_memory_mb() is None or study._peak_memory_mb() > 0.0
    monkeypatch.setitem(sys.modules, "resource", None)
    assert study._peak_memory_mb() is None


def test_a_circuit_only_model_is_not_split_into_a_window(control: problems.Problem) -> None:
    data = problems.scaled(control)
    assert study._split(control, data, "vqc", {"lookback": 6}) is None
    assert study._split(control, data, "mlp", {"lookback": 6}) is not None
