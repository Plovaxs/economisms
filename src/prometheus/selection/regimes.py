"""Two-regime Markov-switching autoregression, estimated by maximum likelihood (PROTOCOL_ATLAS.md
section 10.3).

    y_t = c[s_t] + phi_1 y_(t-1) + ... + phi_p y_(t-p) + sigma[s_t] e_t,   e_t ~ N(0, 1)

with s_t a two-state Markov chain (transition matrix P, P[i, j] = Pr(s_t = j | s_(t-1) = i)). The
intercept and the variance switch (so the regime's mean and volatility do); the autoregressive
coefficients are common. Regime 1 is always the one with the larger variance: the *stress* regime.

Estimation is by EM (Hamilton's filter, Kim's smoother, weighted least squares), from three
starting points, keeping the highest likelihood. Forecasts and regime probabilities use the
*filtered* probabilities, which at period t depend on data up to t only. A period whose value or
lags are missing is never filled: the filter only advances the chain through it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

MAX_ORDER = 4
TOLERANCE = 1e-8
MAX_ITERATIONS = 500
FLOOR = 1e-3
"""Smallest regime standard deviation, as a share of the series' standard deviation."""


class RegimeError(ValueError):
    pass


@dataclass(frozen=True)
class Params:
    intercepts: np.ndarray
    """(2,): c for the calm (0) and the stress (1) regime."""
    phi: np.ndarray
    """(p,): common autoregressive coefficients, lag 1 first."""
    sigmas: np.ndarray
    """(2,): standard deviations, sigmas[0] <= sigmas[1]."""
    transition: np.ndarray
    """(2, 2): rows sum to one."""

    @property
    def order(self) -> int:
        return len(self.phi)


@dataclass(frozen=True)
class Fit:
    params: Params
    loglik: float
    observations: int
    iterations: int

    @property
    def bic(self) -> float:
        k = 2 + self.params.order + 2 + 2
        return -2.0 * self.loglik + k * math.log(self.observations)


@dataclass(frozen=True)
class Filtered:
    stress: np.ndarray
    """(n,): Pr(s_t = stress | y up to t)."""
    forecast: np.ndarray
    """(n,): the forecast of y_(t+1) made at t; NaN where a needed lag is missing."""
    loglik: float


def _lags(y: np.ndarray, order: int) -> np.ndarray:
    n = len(y)
    out = np.full((n, order), np.nan)
    for i in range(1, order + 1):
        out[i:, i - 1] = y[:-i]
    return out


def _usable(y: np.ndarray, x: np.ndarray, start: int) -> np.ndarray:
    ok: np.ndarray = np.isfinite(y) & np.all(np.isfinite(x), axis=1)
    ok[:start] = False
    return ok


def _stationary(transition: np.ndarray) -> np.ndarray:
    p01, p10 = transition[0, 1], transition[1, 0]
    total = p01 + p10
    if total <= 0.0:
        return np.array([0.5, 0.5])
    return np.array([p10 / total, p01 / total])


def _log_densities(y: np.ndarray, x: np.ndarray, ok: np.ndarray, params: Params) -> np.ndarray:
    mean = (
        params.intercepts[None, :] + (x @ params.phi)[:, None]
        if params.order
        else (np.broadcast_to(params.intercepts, (len(y), 2)))
    )
    resid = y[:, None] - mean
    out = -0.5 * (resid / params.sigmas) ** 2 - np.log(params.sigmas) - 0.5 * math.log(2 * math.pi)
    out[~ok] = 0.0
    return np.asarray(out)


def _filter(
    logdens: np.ndarray, ok: np.ndarray, transition: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """Filtered and predicted probabilities, (n, 2) each, and the log likelihood."""
    n = len(ok)
    filtered = np.empty((n, 2))
    predicted = np.empty((n, 2))
    prior = _stationary(transition)
    loglik = 0.0
    for t in range(n):
        predicted[t] = prior
        if ok[t]:
            top = logdens[t].max()
            joint = prior * np.exp(logdens[t] - top)
            total = joint.sum()
            loglik += math.log(total) + top
            filtered[t] = joint / total
        else:
            filtered[t] = prior
        prior = filtered[t] @ transition
    return filtered, predicted, loglik


def _smooth(
    filtered: np.ndarray, predicted: np.ndarray, transition: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Kim's smoother: smoothed probabilities (n, 2) and the summed joint (2, 2) over t >= 1."""
    n = len(filtered)
    smoothed = np.empty_like(filtered)
    smoothed[-1] = filtered[-1]
    joint = np.zeros((2, 2))
    for t in range(n - 2, -1, -1):
        ratio = smoothed[t + 1] / np.maximum(predicted[t + 1], 1e-300)
        pair = filtered[t][:, None] * transition * ratio[None, :]
        smoothed[t] = pair.sum(axis=1)
        joint += pair
    return smoothed, joint


def _m_step(
    y: np.ndarray,
    x: np.ndarray,
    ok: np.ndarray,
    weights: np.ndarray,
    joint: np.ndarray,
    params: Params,
    floor: float,
) -> Params:
    rows = np.flatnonzero(ok)
    yy, xx, ww = y[rows], x[rows], weights[rows]
    order = params.order
    # generalised least squares over (t, regime) pairs: weights w_tk / sigma_k^2
    design = np.zeros((2 * len(rows), 2 + order))
    target = np.concatenate([yy, yy])
    scale = np.concatenate([ww[:, 0] / params.sigmas[0] ** 2, ww[:, 1] / params.sigmas[1] ** 2])
    design[: len(rows), 0] = 1.0
    design[len(rows) :, 1] = 1.0
    if order:
        design[: len(rows), 2:] = xx
        design[len(rows) :, 2:] = xx
    a = design.T @ (design * scale[:, None])
    b = design.T @ (target * scale)
    coef = np.linalg.solve(a + 1e-10 * np.eye(len(b)), b)
    intercepts, phi = coef[:2], coef[2:]
    mean = (
        intercepts[None, :] + (xx @ phi)[:, None]
        if order
        else np.broadcast_to(intercepts, (len(rows), 2))
    )
    resid = yy[:, None] - mean
    sigmas = np.sqrt((ww * resid**2).sum(axis=0) / np.maximum(ww.sum(axis=0), 1e-12))
    sigmas = np.maximum(sigmas, floor)
    rows_sum = joint.sum(axis=1, keepdims=True)
    transition = np.where(rows_sum > 0, joint / np.maximum(rows_sum, 1e-300), params.transition)
    transition = np.clip(transition, 1e-6, 1.0)
    transition /= transition.sum(axis=1, keepdims=True)
    return Params(intercepts, phi, sigmas, transition)


def _ordered(params: Params) -> Params:
    """Regime 1 is the one with the larger variance."""
    if params.sigmas[0] <= params.sigmas[1]:
        return params
    swap = [1, 0]
    return Params(
        params.intercepts[swap],
        params.phi,
        params.sigmas[swap],
        params.transition[np.ix_(swap, swap)],
    )


def _starts(y: np.ndarray, x: np.ndarray, ok: np.ndarray, order: int) -> list[Params]:
    rows = np.flatnonzero(ok)
    design = np.column_stack([np.ones(len(rows)), x[rows]]) if order else np.ones((len(rows), 1))
    coef, *_ = np.linalg.lstsq(design, y[rows], rcond=None)
    sd = float(np.std(y[rows] - design @ coef)) or 1.0
    c, phi = float(coef[0]), np.asarray(coef[1:], dtype=float)
    calm = np.array([[0.95, 0.05], [0.10, 0.90]])
    return [
        Params(np.array([c, c]), phi, np.array([0.7 * sd, 1.5 * sd]), calm),
        Params(
            np.array([c, c]),
            phi,
            np.array([0.5 * sd, 2.5 * sd]),
            np.array([[0.98, 0.02], [0.2, 0.8]]),
        ),
        Params(np.array([c + 0.5 * sd, c - 1.0 * sd]), phi, np.array([0.8 * sd, 1.3 * sd]), calm),
    ]


def _check(y: np.ndarray) -> np.ndarray:
    arr = np.asarray(y, dtype=float)
    if arr.ndim != 1:
        raise RegimeError("one series at a time")
    return arr


def fit(y: np.ndarray, order: int, *, sample_start: int | None = None) -> Fit:
    """Maximum-likelihood fit of the order-`order` model to the whole of `y` (pass the training
    part only). `sample_start` fixes the first usable period, so orders compare on one sample."""
    y = _check(y)
    if not 0 <= order <= MAX_ORDER:
        raise RegimeError(f"order must be 0 to {MAX_ORDER}")
    x = _lags(y, order)
    ok = _usable(y, x, order if sample_start is None else max(order, sample_start))
    used = int(ok.sum())
    if used < 10 * (order + 6):
        raise RegimeError(f"{used} usable periods are too few for order {order}")
    floor = FLOOR * float(np.nanstd(y[ok]))
    best: Fit | None = None
    for start in _starts(y, x, ok, order):
        params = start
        previous = -math.inf
        iterations = 0
        for iterations in range(1, MAX_ITERATIONS + 1):  # noqa: B007
            logdens = _log_densities(y, x, ok, params)
            filtered, predicted, loglik = _filter(logdens, ok, params.transition)
            smoothed, joint = _smooth(filtered, predicted, params.transition)
            if loglik - previous < TOLERANCE * (1.0 + abs(loglik)):
                break
            previous = loglik
            params = _m_step(y, x, ok, smoothed, joint, params, floor)
        logdens = _log_densities(y, x, ok, params)
        loglik = _filter(logdens, ok, params.transition)[2]
        candidate = Fit(_ordered(params), loglik, used, iterations)
        if best is None or candidate.loglik > best.loglik:
            best = candidate
    assert best is not None  # noqa: S101
    return best


def select(y: np.ndarray, max_order: int = MAX_ORDER) -> Fit:
    """The order from 0 to `max_order` with the lowest BIC, all on the same periods."""
    if not 0 <= max_order <= MAX_ORDER:
        raise RegimeError(f"max_order must be 0 to {MAX_ORDER}")
    fits = [fit(y, p, sample_start=max_order) for p in range(max_order + 1)]
    return min(fits, key=lambda f: f.bic)


def run_filter(params: Params, y: np.ndarray) -> Filtered:
    """Filtered stress probabilities and one-step forecasts over all of `y`, with fixed
    parameters. Both at period t use y up to t only."""
    y = _check(y)
    order = params.order
    x = _lags(y, order)
    ok = _usable(y, x, order)
    logdens = _log_densities(y, x, ok, params)
    filtered, _, loglik = _filter(logdens, ok, params.transition)
    ahead = filtered @ params.transition
    nxt = np.column_stack([y[:, None], x[:, : max(order - 1, 0)]])[:, :order]
    known = np.all(np.isfinite(nxt), axis=1) if order else np.ones(len(y), dtype=bool)
    level = nxt @ params.phi if order else np.zeros(len(y))
    forecast = np.where(known, ahead @ params.intercepts + level, np.nan)
    return Filtered(filtered[:, 1], forecast, loglik)


def forecast_path(params: Params, history: np.ndarray, stress: float, horizon: int) -> np.ndarray:
    """Expected values of the next `horizon` periods, given the last `order` values (most recent
    last) and the filtered stress probability at the last period. Exact for this model: the
    expectation is linear in the lags and in the regime probabilities."""
    if horizon < 1:
        raise RegimeError("horizon must be at least 1")
    order = params.order
    window = list(np.asarray(history, dtype=float)[len(history) - order :]) if order else []
    if len(window) != order or not np.all(np.isfinite(window)):
        raise RegimeError("the last `order` values must be known")
    probs = np.array([1.0 - stress, stress])
    out = np.empty(horizon)
    for j in range(horizon):
        probs = probs @ params.transition
        lags = np.array(window[::-1][:order])
        value = float(probs @ params.intercepts + (lags @ params.phi if order else 0.0))
        out[j] = value
        if order:
            window.append(value)
    return out
