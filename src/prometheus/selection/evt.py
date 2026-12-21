"""GARCH(1,1)-EVT value at risk (McNeil and Frey, 2000), PROTOCOL_ATLAS.md section 10.6.

1. A GARCH(1,1) with a constant mean and Student-t innovations is fitted by maximum likelihood to
   the training returns (the `arch` package, on returns scaled by their training standard
   deviation).
2. The standardised residuals' losses (minus the residuals) beyond their `threshold` quantile are
   fitted with a generalised Pareto distribution (shape xi, scale beta).
3. The one-day-ahead return quantile at level alpha is mu + sigma_(t+1) * z_alpha, where z_alpha is
   the GPD tail quantile when alpha lies beyond the threshold and the empirical quantile of the
   residuals otherwise.

Forecasts at t use returns up to t only. A missing return is never filled: the variance moves to
its expected value, omega + (alpha + beta) * sigma_t^2.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
from scipy import stats

THRESHOLDS = (0.90, 0.95)
LEVELS = (0.01, 0.05)


class EvtError(ValueError):
    pass


@dataclass(frozen=True)
class GarchEvt:
    mu: float
    omega: float
    alpha: float
    beta: float
    scale: float
    """Training standard deviation of the returns; the GARCH runs on returns divided by it."""
    threshold: float
    u: float
    """The threshold quantile of the residual losses."""
    xi: float
    gpd_scale: float
    residuals: np.ndarray
    """Training standardised residuals, for quantiles inside the threshold."""
    start_variance: float


def _variances(
    x: np.ndarray, mu: float, omega: float, alpha: float, beta: float, start: float
) -> np.ndarray:
    """sigma_t^2 for t = 0..n: entry t uses x up to t - 1 (entry n is the next day's)."""
    out = np.empty(len(x) + 1)
    out[0] = start
    for t, value in enumerate(x):
        shock = (value - mu) ** 2 if math.isfinite(value) else out[t]
        out[t + 1] = omega + alpha * shock + beta * out[t]
    return out


def fit(returns: np.ndarray, threshold: float) -> GarchEvt:
    """Fit on training returns (finite, at least 250)."""
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1 or len(r) < 250 or not np.all(np.isfinite(r)):
        raise EvtError("need at least 250 finite training returns")
    if threshold not in THRESHOLDS:
        raise EvtError(f"threshold must be one of {THRESHOLDS}")
    from arch import arch_model

    scale = float(r.std())
    if scale <= 0:
        raise EvtError("returns do not vary")
    x = r / scale
    model = arch_model(x, mean="constant", vol="garch", p=1, q=1, dist="t", rescale=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = model.fit(disp="off", show_warning=False)
    mu, omega = float(result.params["mu"]), float(result.params["omega"])
    alpha, beta = float(result.params["alpha[1]"]), float(result.params["beta[1]"])
    persistence = alpha + beta
    start = omega / (1.0 - persistence) if persistence < 1.0 else float(x.var())
    variances = _variances(x, mu, omega, alpha, beta, start)[:-1]
    z = (x - mu) / np.sqrt(variances)
    losses = -z
    u = float(np.quantile(losses, threshold))
    excess = losses[losses > u] - u
    if len(excess) < 10:
        raise EvtError("fewer than 10 exceedances")
    xi, _, gpd_scale = stats.genpareto.fit(excess, floc=0.0)
    return GarchEvt(
        mu, omega, alpha, beta, scale, threshold, u, float(xi), float(gpd_scale), z, start
    )


def residual_quantile(model: GarchEvt, level: float) -> float:
    """z_level: the level quantile of the standardised residuals, from the GPD tail beyond the
    threshold."""
    if not 0.0 < level < 1.0:
        raise EvtError("level must lie in (0, 1)")
    tail = 1.0 - model.threshold
    if level >= tail:
        return float(np.quantile(model.residuals, level))
    ratio = level / tail
    if abs(model.xi) < 1e-9:
        loss = model.u - model.gpd_scale * math.log(ratio)
    else:
        loss = model.u + model.gpd_scale / model.xi * (ratio ** (-model.xi) - 1.0)
    return -loss


def quantiles(
    model: GarchEvt, returns: np.ndarray, levels: tuple[float, ...] = LEVELS
) -> np.ndarray:
    """(n, len(levels)): row t is the forecast for day t + 1 made with returns up to day t."""
    x = np.asarray(returns, dtype=float) / model.scale
    variances = _variances(x, model.mu, model.omega, model.alpha, model.beta, model.start_variance)
    sigma = np.sqrt(variances[1:])
    z = np.array([residual_quantile(model, level) for level in levels])
    out: np.ndarray = (model.mu + sigma[:, None] * z[None, :]) * model.scale
    return out


def pinball(y: np.ndarray, q: np.ndarray, level: float) -> float:
    """Mean quantile (pinball) loss of forecasts q for outcomes y at `level`."""
    diff = np.asarray(y, dtype=float) - np.asarray(q, dtype=float)
    return float(np.mean(np.maximum(level * diff, (level - 1.0) * diff)))


def choose(train: np.ndarray, validation: np.ndarray) -> GarchEvt:
    """The threshold from THRESHOLDS with the lowest validation pinball loss, averaged over LEVELS.
    Validation forecasts are filtered from the end of the training returns on."""
    train = np.asarray(train, dtype=float)
    validation = np.asarray(validation, dtype=float)
    best: tuple[float, GarchEvt] | None = None
    for threshold in THRESHOLDS:
        model = fit(train, threshold)
        q = quantiles(model, np.concatenate([train, validation]))
        ahead = q[len(train) - 1 : -1]
        loss = float(np.mean([pinball(validation, ahead[:, i], lv) for i, lv in enumerate(LEVELS)]))
        if best is None or loss < best[0]:
            best = (loss, model)
    assert best is not None  # noqa: S101
    return best[1]
