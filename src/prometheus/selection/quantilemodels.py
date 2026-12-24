"""Quantile models for T16 (protocol section 3, quantile) and their scores (section 5).

Each model forecasts, for every sample of the T16 panel, next day's 1% and 5% quantiles of the
log return (percent). Models: filtered historical simulation with GARCH(1,1)-t and GARCH with an
extreme-value tail (`selection.evt`, fitted once per portfolio on its training days and filtered
forward, so each forecast conditions on returns up to its decision day only); linear quantile
regression on the decision day's inputs, pooled over portfolios; and LightGBM with the quantile
loss on the last five days' inputs. The basic rules (historical simulation, RiskMetrics) are in
the panel. The deep networks with a pinball loss come through the arena once it has a quantile
kind (after Track L).

Scores: the pinball loss at each level (the task's loss is their mean), and the coverage tests
reported beside it: Kupiec's proportion of failures and Christoffersen's independence and
conditional coverage, per portfolio in time order.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import stats

from prometheus.arena.v2.problems import Problem
from prometheus.selection import evt

LEVELS = (0.01, 0.05)
SAMPLER_SEED = 100
TRIALS_RANDOM, TRIALS = 15, 30
LAST_DAYS = 5
MODELS = ("fhs_garch", "garch_evt", "quantile_regression", "lightgbm_quantile")

Params = Mapping[str, Any]


# ---------------------------------------------------------------- scores


def pinball(y: np.ndarray, q: np.ndarray, level: float) -> float:
    return evt.pinball(y, q, level)


def loss(y: np.ndarray, q: np.ndarray) -> float:
    """Mean pinball loss over `LEVELS`; q is (n, len(LEVELS))."""
    return float(np.mean([pinball(y, q[:, i], lv) for i, lv in enumerate(LEVELS)]))


def kupiec(hits: np.ndarray, level: float) -> dict[str, float]:
    """Proportion-of-failures likelihood ratio (chi-squared, 1 degree of freedom)."""
    n, x = len(hits), int(np.sum(hits))
    rate = x / n if n else 0.0

    def log_likelihood(p: float) -> float:
        out = 0.0
        if n - x:
            out += (n - x) * math.log(1.0 - p) if p < 1.0 else -math.inf
        if x:
            out += x * math.log(p) if p > 0.0 else -math.inf
        return out

    statistic = -2.0 * (log_likelihood(level) - log_likelihood(rate))
    return {
        "exceedances": float(x),
        "rate": rate,
        "lr_pof": statistic,
        "p_pof": float(stats.chi2.sf(statistic, 1)),
    }


def christoffersen(hits: np.ndarray, level: float) -> dict[str, float]:
    """Independence (first-order Markov) and conditional coverage likelihood ratios."""
    h = hits.astype(int)
    pairs = list(zip(h[:-1], h[1:], strict=True))
    n00 = sum(1 for a, b in pairs if a == 0 and b == 0)
    n01 = sum(1 for a, b in pairs if a == 0 and b == 1)
    n10 = sum(1 for a, b in pairs if a == 1 and b == 0)
    n11 = sum(1 for a, b in pairs if a == 1 and b == 1)

    def term(count: int, p: float) -> float:
        return count * math.log(p) if count else 0.0

    p01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    p11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    p = (n01 + n11) / len(pairs) if pairs else 0.0
    unrestricted = term(n00, 1 - p01) + term(n01, p01) + term(n10, 1 - p11) + term(n11, p11)
    restricted = term(n00 + n10, 1 - p) + term(n01 + n11, p)
    independence = max(0.0, -2.0 * (restricted - unrestricted))
    conditional = kupiec(hits, level)["lr_pof"] + independence
    return {
        "lr_ind": independence,
        "p_ind": float(stats.chi2.sf(independence, 1)),
        "lr_cc": conditional,
        "p_cc": float(stats.chi2.sf(conditional, 2)),
    }


def coverage(y: np.ndarray, q: np.ndarray, series: np.ndarray, order: np.ndarray) -> dict[str, Any]:
    """Per level: the pooled exceedance rate, and per portfolio (sorted by `order`, its days) the
    Kupiec and Christoffersen p-values, with how many reject at 5%."""
    out: dict[str, Any] = {}
    for i, level in enumerate(LEVELS):
        hits = y < q[:, i]
        per: dict[str, dict[str, float]] = {}
        for s in np.unique(series):
            own = np.flatnonzero(series == s)
            own = own[np.argsort(order[own], kind="stable")]
            per[str(int(s))] = kupiec(hits[own], level) | christoffersen(hits[own], level)
        out[f"q{level:g}"] = {
            "pooled_rate": float(np.mean(hits)),
            "pinball": pinball(y, q[:, i], level),
            "kupiec_rejections_5pct": sum(v["p_pof"] < 0.05 for v in per.values()),
            "conditional_coverage_rejections_5pct": sum(v["p_cc"] < 0.05 for v in per.values()),
            "per_series": per,
        }
    return out


# ---------------------------------------------------------------- models


@dataclass
class Fitted:
    predict: Callable[[np.ndarray], np.ndarray]
    """Rows of the panel -> (rows, len(LEVELS)) quantiles."""
    validation_loss: float
    record: dict[str, Any] = field(default_factory=dict)


def _positions(problem: Problem, rows: np.ndarray) -> list[tuple[int, int]]:
    """(series, index of the decision day in that series' returns) for each row."""
    lookup = {
        s: {int(d): i for i, d in enumerate(days.astype("datetime64[D]").astype(np.int64))}
        for s, (days, _) in problem.values.items()
    }
    decisions = problem.decision_month.astype("datetime64[D]").astype(np.int64)
    return [
        (int(problem.series[r]), lookup[int(problem.series[r])][int(decisions[r])]) for r in rows
    ]


def _train_end(problem: Problem) -> np.int64:
    return np.int64(
        problem.target_month[problem.train].astype("datetime64[D]").astype(np.int64).max()
    )


def _garch(problem: Problem, kind: str) -> Fitted:
    """Per portfolio: fitted on its training-day returns; the threshold of the EVT tail (and only
    that) is chosen on validation, as in `selection.evt`."""
    end = _train_end(problem)
    forecasts: dict[int, np.ndarray] = {}
    record: dict[str, Any] = {}
    validation_days = (
        problem.target_month[problem.validation].astype("datetime64[D]").astype(np.int64)
    )
    for s, (days, r) in problem.values.items():
        stamp = days.astype("datetime64[D]").astype(np.int64)
        train = r[stamp <= end]
        if kind == "garch_evt":
            later = r[(stamp > end) & (stamp <= validation_days.max())]
            model = evt.choose(train, later)
            forecasts[s] = evt.quantiles(model, r)
        else:
            model = evt.fit(train, evt.THRESHOLDS[0])
            x = r / model.scale
            variances = evt._variances(
                x, model.mu, model.omega, model.alpha, model.beta, model.start_variance
            )
            z = np.quantile(model.residuals, LEVELS)
            forecasts[s] = (model.mu + np.sqrt(variances[1:])[:, None] * z[None, :]) * model.scale
        record[problem.series_names[s]] = {
            "alpha": model.alpha,
            "beta": model.beta,
            **({"threshold": model.threshold} if kind == "garch_evt" else {}),
        }

    def predict(rows: np.ndarray) -> np.ndarray:
        return np.array([forecasts[s][i] for s, i in _positions(problem, rows)])

    validation_loss = loss(problem.target[problem.validation], predict(problem.validation))
    return Fitted(predict, validation_loss, {"fits": record})


def _quantile_regression(problem: Problem) -> Fitted:
    import statsmodels.api as sm

    x_all = sm.add_constant(problem.windows[:, -1, :].astype(float), has_constant="add")
    coefficients = []
    for level in LEVELS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = sm.QuantReg(problem.target[problem.train], x_all[problem.train]).fit(
                q=level, max_iter=5000
            )
        coefficients.append(np.asarray(fitted.params, dtype=float))
    beta = np.column_stack(coefficients)

    def predict(rows: np.ndarray) -> np.ndarray:
        out: np.ndarray = x_all[rows] @ beta
        return np.sort(out, axis=1)  # the 1% quantile never above the 5%

    return Fitted(predict, loss(problem.target[problem.validation], predict(problem.validation)))


def _lightgbm(problem: Problem, p: Params, seed: int) -> Fitted:
    import lightgbm

    def features(rows: np.ndarray) -> np.ndarray:
        last = problem.windows[rows, -LAST_DAYS:, :].reshape(len(rows), -1)
        result: np.ndarray = np.column_stack([last, problem.series[rows]]).astype(np.float32)
        return result

    train, validation = problem.train, problem.validation
    models = []
    rounds = []
    for level in LEVELS:
        model = lightgbm.LGBMRegressor(
            objective="quantile",
            alpha=level,
            n_estimators=int(p["rounds"]),
            learning_rate=float(p["learning_rate"]),
            num_leaves=int(p["leaves"]),
            min_child_samples=int(p["min_leaf"]),
            subsample=float(p["subsample"]),
            subsample_freq=1,
            colsample_bytree=float(p["colsample"]),
            random_state=seed,
            n_jobs=1,
            verbosity=-1,
        )
        model.fit(
            features(train),
            problem.target[train],
            eval_X=(features(validation),),
            eval_y=(problem.target[validation],),
            callbacks=[lightgbm.early_stopping(50, verbose=False)],
        )
        models.append(model)
        rounds.append(int(model.best_iteration_ or p["rounds"]))

    def predict(rows: np.ndarray) -> np.ndarray:
        x = features(rows)
        out = np.column_stack([np.asarray(m.predict(x), dtype=float) for m in models])
        return np.sort(out, axis=1)

    return Fitted(
        predict, loss(problem.target[validation], predict(validation)), {"rounds": rounds}
    )


def space(trial: Any) -> dict[str, Any]:
    """LightGBM's settings (the other models have none to search)."""
    return {
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "leaves": trial.suggest_int("leaves", 4, 64, log=True),
        "rounds": trial.suggest_int("rounds", 100, 1000, log=True),
        "min_leaf": trial.suggest_int("min_leaf", 20, 500, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample": trial.suggest_float("colsample", 0.3, 1.0),
    }


def fit(problem: Problem, name: str, p: Params | None = None, seed: int = 0) -> Fitted:
    if name in ("fhs_garch", "garch_evt"):
        return _garch(problem, name)
    if name == "quantile_regression":
        return _quantile_regression(problem)
    if name == "lightgbm_quantile":
        if p is None:
            raise ValueError("lightgbm_quantile needs its settings")
        return _lightgbm(problem, p, seed)
    raise ValueError(f"unknown quantile model {name!r}")


def search(
    problem: Problem,
    *,
    trials: int = TRIALS,
    random_trials: int = TRIALS_RANDOM,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
) -> dict[str, Any]:
    """LightGBM: TPE on the validation pinball loss (seed 0), then the refit seeds."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    history: list[dict[str, Any]] = []

    def objective(trial: Any) -> float:
        params = space(trial)
        found = fit(problem, "lightgbm_quantile", params, 0)
        history.append(
            {"number": trial.number, "params": params, "validation_loss": found.validation_loss}
        )
        return found.validation_loss

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=SAMPLER_SEED, n_startup_trials=random_trials),
    )
    study.optimize(objective, n_trials=trials)
    best = min(history, key=lambda h: h["validation_loss"])
    refits = [
        {
            "seed": seed,
            "validation_loss": fit(
                problem, "lightgbm_quantile", best["params"], seed
            ).validation_loss,
        }
        for seed in seeds
    ]
    return {
        "best": best["params"],
        "validation_loss": float(np.mean([r["validation_loss"] for r in refits])),
        "trials": history,
        "refits": refits,
    }


def basic_quantiles(problem: Problem) -> dict[str, np.ndarray]:
    """The panel's basic rules as (n, len(LEVELS)) quantile forecasts."""
    return {
        "historical_simulation": np.column_stack(
            [problem.basic["historical_simulation_q01"], problem.basic["historical_simulation_q05"]]
        ),
        "riskmetrics": np.column_stack(
            [problem.basic["riskmetrics_q01"], problem.basic["riskmetrics_q05"]]
        ),
    }
