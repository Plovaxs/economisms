"""Track T task T17: the realised utility of a mean-variance allocation built from forecasts.

T17 is a decision evaluation, not a new forecasting panel: a model's forecasts of next month's
excess return (the second arena's N3) and volatility (N2) for the 15 portfolios become weights,
and the weights earn the realised returns. Its months and split are N3's (training to 2002-12,
validation to 2010-12), because its inputs are N3 and N2 forecasts; only months in which all 15
portfolios exist and 60 earlier months give a correlation are used (from 1995-07).

Decision (protocol section 5): maximise w'mu - (gamma / 2) w' Sigma w with gamma = 5, long only,
weights summing to at most 1 (the rest earns the risk-free rate, so excess returns are what
count). Sigma = D C D: D the forecast volatilities, C the correlation of the 60 monthly excess
returns before the decision month's end (known then). Cost: 10 basis points per unit of
turnover, the sum of absolute weight changes from last month's weights (not drifted).

Realised utility per month: u = R - (gamma / 2) R**2, R the net excess return (decimal); the
task's loss is minus its mean. Sharpe ratio (annualised) and maximum drawdown are reported.
Benchmarks: equal weights (fully invested) and the mean-variance allocation of the historical
mean and the 60-month volatility.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from prometheus.arena.v2 import sources
from prometheus.arena.v2.problems import monthly_from_daily
from prometheus.selection.panels.core import PANEL_MANIFESTS, PROTOCOL, DataError, write_manifest

RISK_AVERSION = 5.0
COST = 0.001
"""10 basis points per unit of turnover."""
CORRELATION_MONTHS = 60
TRAIN_END = np.datetime64("2002-12", "M")
VALIDATION_END = np.datetime64("2010-12", "M")


def project(v: np.ndarray) -> np.ndarray:
    """Euclidean projection onto {w >= 0, sum(w) <= 1}."""
    clipped: np.ndarray = np.maximum(v, 0.0)
    if clipped.sum() <= 1.0:
        return clipped
    ordered = np.sort(v)[::-1]
    running = np.cumsum(ordered) - 1.0
    k = np.arange(1, len(v) + 1)
    rho = int(np.flatnonzero(ordered - running / k > 0)[-1])
    out: np.ndarray = np.maximum(v - running[rho] / (rho + 1), 0.0)
    return out


def mean_variance_weights(
    mu: np.ndarray,
    sigma: np.ndarray,
    correlation: np.ndarray,
    gamma: float = RISK_AVERSION,
    tolerance: float = 1e-12,
    max_steps: int = 20_000,
) -> np.ndarray:
    """argmax w'mu - gamma/2 w'Sigma w over w >= 0, sum(w) <= 1 (decimal returns), by
    accelerated projected gradient (FISTA); the problem is convex, so this is its optimum."""
    if not (np.isfinite(mu).all() and np.isfinite(sigma).all() and (sigma > 0).all()):
        raise DataError("forecasts must be finite, with positive volatilities")
    cov = np.outer(sigma, sigma) * correlation
    step = 1.0 / (gamma * float(np.linalg.eigvalsh(cov)[-1]))

    def objective(x: np.ndarray) -> float:
        return float(-(x @ mu) + 0.5 * gamma * x @ cov @ x)

    def advance(x: np.ndarray) -> np.ndarray:
        return project(x + step * (mu - gamma * cov @ x))

    w = np.zeros(len(mu))
    y, momentum = w.copy(), 1.0
    for _ in range(max_steps):
        following = advance(y)
        if objective(following) > objective(w):  # adaptive restart: drop the momentum
            y, momentum = w.copy(), 1.0
            following = advance(w)
        next_momentum = (1.0 + math.sqrt(1.0 + 4.0 * momentum**2)) / 2.0
        y = following + (momentum - 1.0) / next_momentum * (following - w)
        w, momentum = following, next_momentum
        # stop on the optimality residual (the projected-gradient step from w itself)
        if float(np.max(np.abs(advance(w) - w))) < tolerance:
            return w
    raise DataError("the allocation did not converge")


def trailing_correlation(
    excess: np.ndarray, t: int, months: int = CORRELATION_MONTHS
) -> np.ndarray:
    """Correlation of the `months` rows of excess returns ending at row t (inclusive)."""
    if t + 1 < months:
        raise DataError(f"row {t} has fewer than {months} months before it")
    window = excess[t - months + 1 : t + 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        correlation: np.ndarray = np.corrcoef(window, rowvar=False)
    if not np.isfinite(correlation).all():
        raise DataError(f"row {t}: a portfolio has no variation in its window")
    return correlation


def evaluate(
    weights: np.ndarray, realised: np.ndarray, gamma: float = RISK_AVERSION, cost: float = COST
) -> dict[str, float]:
    """Weights (months, assets) chosen at each decision, realised excess returns (decimal) of the
    month after. The first month's turnover is from cash."""
    previous = np.vstack([np.zeros((1, weights.shape[1])), weights[:-1]])
    turnover = np.abs(weights - previous).sum(axis=1)
    net = (weights * realised).sum(axis=1) - cost * turnover
    wealth = np.cumprod(1.0 + net)
    peak = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]
    spread = float(np.std(net, ddof=1)) if len(net) > 1 else 0.0
    return {
        "mean_utility": float(np.mean(net - 0.5 * gamma * net**2)),
        "sharpe_annualised": float(np.mean(net) / spread * math.sqrt(12)) if spread > 0 else 0.0,
        "max_drawdown": float(np.max(1.0 - wealth / peak)),
        "mean_turnover": float(np.mean(turnover)),
        "months": float(len(net)),
    }


def allocate(
    mu: np.ndarray, sigma: np.ndarray, excess_history: np.ndarray, rows: np.ndarray
) -> np.ndarray:
    """Weights at each decision row, from forecasts (rows, assets) of the month after it."""
    return np.vstack(
        [
            mean_variance_weights(m, s, trailing_correlation(excess_history, int(t)))
            for m, s, t in zip(mu, sigma, rows, strict=True)
        ]
    )


def historical_forecasts(excess: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The benchmark's forecasts at each decision row: the expanding mean and the 60-month
    standard deviation of excess returns up to that row."""
    mu = np.vstack([excess[: t + 1].mean(axis=0) for t in rows])
    sigma = np.vstack(
        [excess[t - CORRELATION_MONTHS + 1 : t + 1].std(axis=0, ddof=1) for t in rows]
    )
    return mu, sigma


def monthly_excess(
    data_dir: Path = sources.DATA_DIR,
) -> tuple[np.ndarray, tuple[str, ...], np.ndarray]:
    """Months where all 15 portfolios exist, their names, and excess returns (decimal)."""
    rows = sources.read_checked(sources.DAILY_FILE, data_dir)
    header, body = rows[0], rows[1:]
    days = np.array([np.datetime64(r[0], "D") for r in body])
    rf_column = header.index("rf")
    free = {
        d: float(r[rf_column]) / 100.0
        for d, r in zip(days.astype(object).tolist(), body, strict=True)
        if r[rf_column] != ""
    }
    names = (*sources.REGIONS, *sources.INDUSTRIES)
    tables: dict[str, Mapping[str, np.ndarray]] = {}
    for name in names:
        column = header.index(name)
        present = np.array([r[column] != "" for r in body])
        simple = np.array(
            [float(r[column]) / 100.0 for r, p in zip(body, present, strict=True) if p]
        )
        tables[name] = monthly_from_daily(days[present], simple, free)
    common = sorted(set.intersection(*(set(t["month"].tolist()) for t in tables.values())))
    months = np.array(common, dtype="datetime64[M]")
    excess = np.column_stack(
        [
            np.array(
                [
                    dict(zip(t["month"].tolist(), t["excess"].tolist(), strict=True))[m]
                    for m in months.tolist()
                ]
            )
            / 100.0
            for t in tables.values()
        ]
    )
    return months, names, excess


def decision_rows(months: np.ndarray) -> dict[str, np.ndarray]:
    """Decision rows of each part: the target month (row + 1) decides the part; a decision
    needs `CORRELATION_MONTHS` months up to it."""
    rows = np.arange(CORRELATION_MONTHS - 1, len(months) - 1)
    target = months[rows + 1]
    return {
        "train": rows[target <= TRAIN_END],
        "validation": rows[(target > TRAIN_END) & (target <= VALIDATION_END)],
        "test": rows[target > VALIDATION_END],
    }


def manifest(months: np.ndarray, names: tuple[str, ...]) -> dict[str, object]:
    """What T17 will score, fixed before any forecast is turned into weights. No value."""
    parts = decision_rows(months)
    return {
        "panel": "T17",
        "kind": "decision evaluation of N3 (return) and N2 (volatility) forecasts",
        "protocol": PROTOCOL,
        "assets": list(names),
        "decision": {
            "risk_aversion": RISK_AVERSION,
            "constraints": "long only, weights sum to at most 1, the rest risk-free",
            "covariance": f"forecast volatilities times the {CORRELATION_MONTHS}-month trailing "
            "correlation of excess returns",
            "cost_per_unit_turnover": COST,
            "turnover": "sum of absolute weight changes from last month's (undrifted) weights",
            "utility": "mean of R - gamma/2 R^2, R the net monthly excess return (decimal)",
            "reported": ["sharpe_annualised", "max_drawdown", "mean_turnover"],
            "benchmarks": [
                "equal weights (fully invested)",
                "historical mean and 60-month volatility through the same allocation",
            ],
        },
        "split": {
            "rule": "N3's split, by target month",
            "train_end": str(TRAIN_END),
            "validation_end": str(VALIDATION_END),
            "first_decision": str(months[CORRELATION_MONTHS - 1]),
        },
        "samples": {k: len(v) for k, v in parts.items()},
        "sources": {sources.DAILY_FILE: "checked by arena.v2.sources.read_checked"},
        "note": "Written before any forecast was allocated. Research evidence only.",
    }


def record(
    directory: Path = PANEL_MANIFESTS, write: bool = True, data_dir: Path = sources.DATA_DIR
) -> dict[str, object]:
    months, names, _ = monthly_excess(data_dir)
    entry = manifest(months, names)
    if write:
        write_manifest(entry, directory)
    return entry
