"""Track T jobs for the univariate econometric models of PROTOCOL_PANELS.md section 3: AR, ARIMA and
ETS on every regression panel.

The arena's `econometric` code reads `Problem.values`, a gap-free series per entity, which the
track T panels do not fill (they never fill a missing period). This module works per series on a
regular grid of target dates instead, with a missing period left as NaN:

- `ar`: least squares on the training dates whose target and lags are all known; a forecast whose
  lag is missing gets the series' training mean (counted in the record).
- `arima`, `ets`: statsmodels state-space models, which pass over missing values in the Kalman
  filter. Parameters are estimated on the training dates; the one-step forecasts over the whole
  development series use those parameters.

The candidate settings are the arena's (`econometric.candidates`): AR orders 1, 2, 3, 4, 6, 12, 13
and 24 up to the window, ARIMA (p, d, q) with p <= 3, d <= 1, q <= 2, and ETS with a level or a
damped trend. ETS adds a seasonal version on monthly and quarterly panels, where the frequency has
seasons. Each series keeps the candidate with the lowest validation error in standardised units,
as the arena's `econometric.select` does. A series where no candidate fits gets its training mean.
The job is scored with the arena's loss on validation. The input is a development problem, so no
test row exists.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from typing import Any

import numpy as np

from prometheus.selection import regimejobs

MODELS = ("ar", "arima", "ets")
AR_ORDERS = (1, 2, 3, 4, 6, 12, 13, 24)
ARIMA_ORDERS = tuple((p, d, q) for p in (0, 1, 2, 3) for d in (0, 1) for q in (0, 1, 2))
SEASONS = {"M": 12, "Q": 4}


class SeriesJobError(ValueError):
    pass


def candidates(model: str, frequency: str, max_lookback: int) -> list[dict[str, Any]]:
    if model == "ar":
        return [{"p": p} for p in AR_ORDERS if p <= max_lookback]
    if model == "arima":
        return [{"order": list(o)} for o in ARIMA_ORDERS]
    if model == "ets":
        out: list[dict[str, Any]] = [
            {"trend": False, "damped": False, "seasonal": None},
            {"trend": True, "damped": True, "seasonal": None},
        ]
        if frequency in SEASONS:
            out.append({"trend": False, "damped": False, "seasonal": SEASONS[frequency]})
        return out
    raise SeriesJobError(f"unknown model {model!r}")


def on_grid(problem: Any, s: int, frequency: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """(development rows of series s, the series on its grid with NaN for missing periods, each
    row's grid position, the number of grid periods up to the last training target)."""
    step = regimejobs.step_months(frequency)
    rows = np.sort(np.concatenate([problem.train, problem.validation]))
    mine = rows[problem.series[rows] == s]
    months = problem.target_month[mine].astype("datetime64[M]")
    on = regimejobs.grid(months.min(), months.max(), step)  # starts on a value: ETS needs it
    where = regimejobs.position(on, months)
    y = np.full(len(on), np.nan)
    y[where] = problem.target[mine]
    y = regimejobs.known_values(problem, mine, on, y)
    trained = np.isin(mine, problem.train)
    train_stop = int(where[trained].max()) + 1 if trained.any() else 0
    return mine, y, where, train_stop


def ar_forecasts(y: np.ndarray, train_stop: int, p: int) -> np.ndarray:
    """One-step forecasts for every grid period (NaN where a lag is missing)."""
    n = len(y)
    lags = np.column_stack(
        [np.ones(n)] + [np.r_[np.full(k, np.nan), y[: n - k]] for k in range(1, p + 1)]
    )
    usable = np.isfinite(y) & np.all(np.isfinite(lags), axis=1)
    usable[train_stop:] = False
    if usable.sum() < 3 * (p + 1):
        raise SeriesJobError(f"too few complete training periods for AR({p})")
    beta = np.linalg.lstsq(lags[usable], y[usable], rcond=None)[0]
    out: np.ndarray = lags @ beta
    return out


def _state_space(model: str, config: Mapping[str, Any], y: np.ndarray) -> Any:
    from statsmodels.tsa.statespace.exponential_smoothing import ExponentialSmoothing
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    if model == "ets":
        return ExponentialSmoothing(
            y,
            trend=bool(config["trend"]),
            damped_trend=bool(config["damped"]),
            seasonal=config["seasonal"],
        )
    p, d, q = config["order"]
    return SARIMAX(y, order=(p, d, q), trend="c" if d == 0 else "n")


def state_space_forecasts(
    model: str, config: Mapping[str, Any], y: np.ndarray, train_stop: int
) -> np.ndarray:
    """One-step forecasts for every grid period, parameters from the training periods."""
    training = y[:train_stop]
    if np.isfinite(training).sum() < 20:
        raise SeriesJobError("too few training periods for a state-space model")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = _state_space(model, config, training).fit(disp=False, maxiter=200)
        full = _state_space(model, config, y).smooth(fitted.params)
        out: np.ndarray = np.asarray(full.predict(start=0, end=len(y) - 1), dtype=float)
    return out


def forecasts(model: str, config: Mapping[str, Any], y: np.ndarray, train_stop: int) -> np.ndarray:
    if model == "ar":
        return ar_forecasts(y, train_stop, int(config["p"]))
    return state_space_forecasts(model, config, y, train_stop)


def run(problem: Any, model: str, frequency: str) -> dict[str, Any]:
    """Per series: the candidate with the lowest validation error, then the arena's loss."""
    from prometheus.arena.v2 import measures, problems

    if len(problem.test):
        raise SeriesJobError("series jobs take the development problem, without its test part")
    data = problems.scaled(problem)
    forecast = np.full(len(problem.target), np.nan)
    validation = np.zeros(len(problem.target), dtype=bool)
    validation[problem.validation] = True
    chosen: dict[str, Any] = {}
    fallback = 0
    tried = 0
    for s in np.unique(problem.series[problem.validation]):
        mine, y, where, train_stop = on_grid(problem, int(s), frequency)
        own_train = mine[~validation[mine]]
        mean = float(problem.target[own_train].mean()) if len(own_train) else 0.0
        checked = mine[validation[mine]]
        at = where[validation[mine]]
        best: tuple[float, dict[str, Any], np.ndarray, int] | None = None
        for config in candidates(model, frequency, int(problem.max_lookback)):
            tried += 1
            try:
                made = forecasts(model, config, y, train_stop)[at]
            except (SeriesJobError, ValueError, np.linalg.LinAlgError):
                continue
            missing = int((~np.isfinite(made)).sum())
            made = np.where(np.isfinite(made), made, mean)
            loss = float(np.mean(((problem.target[checked] - made) / data.scale[checked]) ** 2))
            if math.isfinite(loss) and (best is None or loss < best[0]):
                best = (loss, config, made, missing)
        name = str(problem.series_names[s])
        if best is None:
            forecast[checked] = mean
            fallback += len(checked)
            chosen[name] = None
            continue
        forecast[checked] = best[2]
        fallback += best[3]
        chosen[name] = best[1]
    rows = problem.validation
    return {
        "validation_loss": measures.score(problem, data, rows, forecast[rows]),
        "chosen": chosen,
        "candidates_tried": tried,
        "series_without_a_fit": sum(v is None for v in chosen.values()),
        "fallback_rows": fallback,
    }


def applies(entry: Mapping[str, Any]) -> bool:
    """Regression panels at a monthly, quarterly or annual frequency (section 3)."""
    return regimejobs.applies(entry)
