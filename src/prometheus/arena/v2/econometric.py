"""Econometric models, one per series.

Each has a few candidate settings (orders). For every series the one with the lowest validation loss
is kept. Coefficients are estimated on the series' training period and then held fixed; a
forecast for target month t+1 runs the recursion over every observation up to t, and none after.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from prometheus.arena.v2.problems import Problem, Scaled

Config = Mapping[str, Any]
HORIZON_DAYS = 21
"""Trading days assumed in the month being forecast by the GARCH models."""
SIMULATIONS = 500
GARCH = ("garch", "egarch", "gjr_garch")


ONE_MONTH = np.timedelta64(1, "M")


def models_for(problem: Problem) -> tuple[str, ...]:
    if problem.kind == "classification":
        return ("logit", "probit")
    names: list[str] = ["ets", "ar", "arima"]
    if problem.name in ("n1_inflation", "e_inflation"):
        names.append("sarima")
    if problem.name in ("e_volatility", "e_market_return"):
        names += ["arimax", "var"]
    if problem.name in ("n2_volatility", "e_volatility"):
        names += [*GARCH, "har_rv"]
    return tuple(names)


def candidates(problem: Problem, name: str) -> list[dict[str, Any]]:
    if name == "ets":
        out: list[dict[str, Any]] = [
            {"trend": False, "damped": False, "seasonal": None},
            {"trend": True, "damped": True, "seasonal": None},
        ]
        if problem.name in ("n1_inflation", "e_inflation"):
            out.append({"trend": False, "damped": False, "seasonal": 12})
        return out
    if name == "ar":
        limit = problem.max_lookback
        return [{"p": p} for p in (1, 2, 3, 4, 6, 12, 13, 24) if p <= limit]
    if name in ("arima", "arimax"):
        orders = [(p, d, q) for p in (0, 1, 2, 3) for d in (0, 1) for q in (0, 1, 2)]
        if name == "arimax":
            orders = [(p, 0, q) for p in (0, 1, 2, 3) for q in (0, 1)]
        return [{"order": list(o)} for o in orders]
    if name == "sarima":
        return [
            {"order": [p, d, 1], "seasonal": [sp, sd, 1, 12]}
            for p in (0, 1, 2)
            for d in (0, 1)
            for sp in (0, 1)
            for sd in (0, 1)
        ]
    if name == "var":
        return [{"p": p} for p in (1, 2, 3, 6) if p <= problem.max_lookback]
    if name in (*GARCH, "har_rv", "logit", "probit"):
        return [{}]
    raise ValueError(f"unknown model {name!r}")


def _positions(problem: Problem, series: int, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The series' values and, for each row, the position of its target among them."""
    months, values = problem.values[series]
    index = np.searchsorted(months, problem.target_month[rows])
    if not np.allclose(values[index], problem.target[rows]):
        raise ValueError(f"{problem.name}: rows and series do not match")
    return values, index


def _state_space(name: str, config: Config, y: np.ndarray, exog: np.ndarray | None) -> Any:
    from statsmodels.tsa.statespace.exponential_smoothing import (
        ExponentialSmoothing,
    )
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    if name == "ets":
        return ExponentialSmoothing(
            y,
            trend=bool(config["trend"]),
            damped_trend=bool(config["damped"]),
            seasonal=config["seasonal"],
        )
    p, d, q = config["order"]
    seasonal = tuple(config["seasonal"]) if name == "sarima" else (0, 0, 0, 0)
    constant = "c" if d == 0 and seasonal[1:2] in ((), (0,)) else "n"
    return SARIMAX(y, exog=exog, order=(p, d, q), seasonal_order=seasonal, trend=constant)


def _one_step(
    name: str,
    config: Config,
    values: np.ndarray,
    train_stop: int,
    exog: np.ndarray | None = None,
) -> np.ndarray:
    """E[y_k | y_0..y_{k-1}] for every k, coefficients estimated on values[:train_stop]."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        train = _state_space(
            name, config, values[:train_stop], None if exog is None else exog[:train_stop]
        )
        fitted = train.fit(disp=False, maxiter=200)
        full = _state_space(name, config, values, exog).smooth(fitted.params)
        out: np.ndarray = np.asarray(full.predict(start=0, end=len(values) - 1), dtype=float)
    return out


def _lagged(values: np.ndarray, index: np.ndarray, p: int) -> np.ndarray:
    """[1, y[k-1], ..., y[k-p]] for each k in `index`."""
    return np.column_stack([np.ones(len(index)), *[values[index - i] for i in range(1, p + 1)]])


def _ols(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    solution: np.ndarray = np.linalg.lstsq(x, y, rcond=None)[0]
    return solution


def _autoregression(
    problem: Problem, config: Config, series: int, rows: np.ndarray, train: np.ndarray
) -> np.ndarray:
    values, index = _positions(problem, series, rows)
    _, train_index = _positions(problem, series, train)
    p = int(config["p"])
    fit_index = np.arange(p, train_index.max() + 1)
    weights = _ols(_lagged(values, fit_index, p), values[fit_index])
    result: np.ndarray = _lagged(values, index, p) @ weights
    return result


def _var(
    problem: Problem, data: Scaled, config: Config, rows: np.ndarray, train: np.ndarray
) -> np.ndarray:
    """The target equation of a vector autoregression of the window's channels."""
    p = int(config["p"])

    def design(which: np.ndarray) -> np.ndarray:
        steps = data.x[which, -p:].reshape(len(which), -1)
        return np.column_stack([np.ones(len(which)), steps])

    weights = _ols(design(train), data.y[train])
    result: np.ndarray = design(rows) @ weights * data.scale[rows] + data.center[rows]
    return result


def _arimax(
    problem: Problem, data: Scaled, config: Config, rows: np.ndarray, train: np.ndarray
) -> np.ndarray:
    """ARMA errors around the other channels as they stood at the decision month."""
    every = np.argsort(problem.decision_month, kind="stable")
    others = [c for c in range(problem.n_channels) if c != problem.target_channel]
    exog = data.x[every][:, -1, others].astype(float)
    y = problem.target[every].astype(float)
    position = np.empty(len(every), dtype=int)
    position[every] = np.arange(len(every))
    stop = int(position[train].max()) + 1
    prediction = _one_step("arimax", config, y, stop, exog)
    result: np.ndarray = prediction[position[rows]]
    return result


def _har(problem: Problem, series: int, rows: np.ndarray, train: np.ndarray) -> np.ndarray:
    """A HAR-type regression on the decision month, its last five days and its last day."""
    days, logs = problem.daily[series]
    month = days.astype("datetime64[M]")

    def design(which: np.ndarray) -> np.ndarray:
        out = []
        for decided in problem.decision_month[which]:
            start, stop = np.searchsorted(month, [decided, decided + ONE_MONTH])
            own = logs[start:stop]
            out.append(
                [
                    1.0,
                    0.5 * math.log(max(float(np.sum(own**2)), 1e-12)),
                    0.5 * math.log(max(float(np.sum(own[-5:] ** 2)), 1e-12)),
                    100.0 * abs(float(own[-1])),
                ]
            )
        return np.array(out)

    weights = _ols(design(train), problem.target[train])
    result: np.ndarray = design(rows) @ weights
    return result


def garch_variances(
    name: str, params: Mapping[str, float], returns: np.ndarray, first: float
) -> np.ndarray:
    """One-step conditional variances, (n + 1,): entry k is made from returns[:k]."""
    mu = params["mu"]
    omega, alpha, beta = params["omega"], params["alpha[1]"], params["beta[1]"]
    gamma = params.get("gamma[1]", 0.0)
    out = np.empty(len(returns) + 1)
    out[0] = first
    expected = math.sqrt(2.0 / math.pi)
    for k, value in enumerate(returns - mu):
        previous = out[k]
        if name == "egarch":
            z = value / math.sqrt(previous)
            log_next = omega + alpha * (abs(z) - expected) + gamma * z + beta * math.log(previous)
            out[k + 1] = math.exp(min(max(log_next, -30.0), 30.0))
        else:
            shock = value * value
            out[k + 1] = omega + (alpha + (gamma if value < 0 else 0.0)) * shock + beta * previous
    return out


def garch_horizon(
    name: str, params: Mapping[str, float], next_variance: np.ndarray, horizon: int
) -> np.ndarray:
    """The sum of the next `horizon` daily variances expected at each origin."""
    omega, alpha, beta = params["omega"], params["alpha[1]"], params["beta[1]"]
    gamma = params.get("gamma[1]", 0.0)
    if name != "egarch":
        persistence = alpha + gamma / 2.0 + beta
        current, total = next_variance.copy(), next_variance.copy()
        for _ in range(horizon - 1):
            current = omega + persistence * current
            total += current
        return total
    rng = np.random.default_rng(0)
    nu = params["nu"]
    shocks = rng.standard_t(nu, size=(horizon - 1, SIMULATIONS)) * math.sqrt((nu - 2.0) / nu)
    log_current = np.repeat(np.log(next_variance)[:, None], SIMULATIONS, axis=1)
    total = next_variance.copy()
    expected = math.sqrt(2.0 / math.pi)
    for z in shocks:
        log_current = omega + alpha * (np.abs(z) - expected) + gamma * z + beta * log_current
        log_current = np.clip(log_current, -30.0, 30.0)
        total += np.exp(log_current).mean(axis=1)
    return total


def fit_garch(name: str, returns: np.ndarray) -> dict[str, float]:
    """Maximum likelihood with Student-t errors; `returns` in percent."""
    from arch import arch_model

    model = arch_model(
        returns,
        mean="constant",
        vol="egarch" if name == "egarch" else "garch",
        p=1,
        o=0 if name == "garch" else 1,
        q=1,
        dist="t",
        rescale=False,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = model.fit(disp="off", show_warning=False)
    return {str(k): float(v) for k, v in result.params.items()}


def _garch(
    problem: Problem, name: str, series: int, rows: np.ndarray, train: np.ndarray
) -> np.ndarray:
    days, logs = problem.daily[series]
    returns = 100.0 * logs
    month = days.astype("datetime64[M]")
    train_stop = int(np.searchsorted(month, problem.target_month[train].max() + ONE_MONTH))
    params = fit_garch(name, returns[:train_stop])
    variances = garch_variances(name, params, returns, float(returns[:train_stop].var()))

    def raw(which: np.ndarray) -> np.ndarray:
        after = np.searchsorted(month, problem.decision_month[which] + ONE_MONTH)
        total = garch_horizon(name, params, variances[after], HORIZON_DAYS)
        result: np.ndarray = 0.5 * np.log(total / 1e4)
        return result

    # the log of an expected variance is not the expected log: the training gap is added back
    correction = float(np.mean(problem.target[train] - raw(train)))
    return raw(rows) + correction


def _binary(data: Scaled, name: str, rows: np.ndarray, train: np.ndarray) -> np.ndarray:
    import statsmodels.api as sm

    def design(which: np.ndarray) -> np.ndarray:
        return np.column_stack([np.ones(len(which)), data.x[which, -1].astype(float)])

    model = (sm.Logit if name == "logit" else sm.Probit)(data.y[train], design(train))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = model.fit(disp=0, maxiter=200)
    out: np.ndarray = np.asarray(result.predict(design(rows)), dtype=float)
    return out


def forecast(
    problem: Problem,
    data: Scaled,
    name: str,
    config: Config,
    series: int,
    rows: np.ndarray,
) -> np.ndarray:
    """Forecasts (raw units, or probabilities) of `rows`, all of one series."""
    train = problem.train[problem.series[problem.train] == series]
    if name in ("ets", "arima", "sarima"):
        values, index = _positions(problem, series, rows)
        _, train_index = _positions(problem, series, train)
        prediction = _one_step(name, config, values[: index.max() + 1], train_index.max() + 1)
        result: np.ndarray = prediction[index]
        return result
    if name == "ar":
        return _autoregression(problem, config, series, rows, train)
    if name == "var":
        return _var(problem, data, config, rows, train)
    if name == "arimax":
        return _arimax(problem, data, config, rows, train)
    if name == "har_rv":
        return _har(problem, series, rows, train)
    if name in GARCH:
        return _garch(problem, name, series, rows, train)
    if name in ("logit", "probit"):
        return _binary(data, name, rows, train)
    raise ValueError(f"unknown model {name!r}")


def select(
    problem: Problem, data: Scaled, name: str, series: Sequence[int] | None = None
) -> tuple[list[dict[str, Any]], np.ndarray, list[dict[str, Any]]]:
    """(the setting kept for each series, validation forecasts in the order of `problem.validation`,
    what every candidate scored)."""
    wanted = range(len(problem.series_names)) if series is None else series
    chosen: list[dict[str, Any]] = []
    kept = np.full(len(problem.validation), np.nan)
    trials: list[dict[str, Any]] = []
    for s in wanted:
        mine = problem.series[problem.validation] == s
        rows = problem.validation[mine]
        best, best_config, best_forecast = math.inf, None, None
        for config in candidates(problem, name):
            try:
                prediction = forecast(problem, data, name, config, s, rows)
            except (np.linalg.LinAlgError, ValueError) as error:
                trials.append({"series": int(s), "config": config, "error": str(error)[:200]})
                continue
            loss = float(np.mean(((problem.target[rows] - prediction) / data.scale[rows]) ** 2))
            trials.append({"series": int(s), "config": config, "validation_loss": loss})
            if math.isfinite(loss) and loss < best:
                best, best_config, best_forecast = loss, config, prediction
        if best_config is None or best_forecast is None:
            raise ValueError(f"{problem.name}/{name}: no candidate fits series {s}")
        chosen.append(best_config)
        kept[mine] = best_forecast
    return chosen, kept, trials
