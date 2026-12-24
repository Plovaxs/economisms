"""Count models for T13 (protocol section 3, count) and the Poisson deviance (section 5).

Models: Poisson and negative binomial regression (log link) on the decision quarter's inputs and
the log counts of the last four quarters, and LightGBM with the Poisson objective; the basic
rules (persistence, the expanding mean, the four-quarter mean) are in the panel. The deep
networks with a Poisson loss come through the arena once it has a count kind (after Track L).

Every forecast is floored at `MU_FLOOR` before it is scored: a forecast of zero failures for a
quarter that has one has an infinite deviance, and the floor is the same for every model and
basic rule.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from prometheus.arena.v2.problems import Problem

MU_FLOOR = 0.1
SAMPLER_SEED = 100
TRIALS_RANDOM, TRIALS = 15, 30
LAGS = 4
MODELS = ("poisson", "negative_binomial", "lightgbm_poisson")

Params = Mapping[str, Any]


def deviance(y: np.ndarray, mu: np.ndarray) -> float:
    """Mean Poisson deviance, 2 [y log(y / mu) - (y - mu)], with mu floored at `MU_FLOOR`."""
    m = np.maximum(np.asarray(mu, dtype=float), MU_FLOOR)
    y = np.asarray(y, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(y > 0, y * np.log(y / m), 0.0)
    return float(np.mean(2.0 * (term - (y - m))))


def features(problem: Problem, rows: np.ndarray) -> np.ndarray:
    """The decision quarter's inputs, with counts as log(1 + count) and the last `LAGS` log
    counts; the raw count would make a log-link model explode."""
    names = list(problem.channel_names)
    window = problem.windows[rows].astype(float)
    last = window[:, -1, :]
    keep = [i for i, n in enumerate(names) if n not in ("count", "mean_4")]
    columns = [last[:, keep], np.log1p(last[:, [names.index("mean_4")]])]
    log_count = window[:, :, names.index("log_count")]
    columns.append(log_count[:, -LAGS:-1])
    out: np.ndarray = np.column_stack(columns)
    return out


@dataclass
class Fitted:
    predict: Callable[[np.ndarray], np.ndarray]
    validation_loss: float
    record: dict[str, Any] = field(default_factory=dict)


def _standardiser(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = x.mean(axis=0)
    spread = x.std(axis=0)
    safe: np.ndarray = np.where(spread > 0, spread, 1.0)
    return mean, safe


def _glm(problem: Problem, family: str) -> Fitted:
    import statsmodels.api as sm

    x_train = features(problem, problem.train)
    mean, spread = _standardiser(x_train)

    def design(rows: np.ndarray) -> np.ndarray:
        out: np.ndarray = sm.add_constant(
            (features(problem, rows) - mean) / spread, has_constant="add"
        )
        return out

    y = problem.target[problem.train]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if family == "poisson":
            result = sm.GLM(y, design(problem.train), family=sm.families.Poisson()).fit()
            record: dict[str, Any] = {}
        else:
            result = sm.NegativeBinomial(y, design(problem.train)).fit(disp=0, maxiter=500)
            record = {
                "alpha": float(result.params[-1]),
                "converged": bool(result.mle_retvals["converged"]),
            }
    params = np.asarray(result.params, dtype=float)
    beta = params if family == "poisson" else params[:-1]

    def predict(rows: np.ndarray) -> np.ndarray:
        out: np.ndarray = np.exp(np.clip(design(rows) @ beta, -20.0, 20.0))
        return out

    loss = deviance(problem.target[problem.validation], predict(problem.validation))
    return Fitted(predict, loss, record)


def _lightgbm(problem: Problem, p: Params, seed: int) -> Fitted:
    import lightgbm

    model = lightgbm.LGBMRegressor(
        objective="poisson",
        n_estimators=int(p["rounds"]),
        learning_rate=float(p["learning_rate"]),
        num_leaves=int(p["leaves"]),
        min_child_samples=int(p["min_leaf"]),
        subsample=float(p["subsample"]),
        subsample_freq=1,
        reg_lambda=float(p["l2"]),
        random_state=seed,
        n_jobs=1,
        verbosity=-1,
    )
    model.fit(features(problem, problem.train), problem.target[problem.train])

    def predict(rows: np.ndarray) -> np.ndarray:
        out: np.ndarray = np.asarray(model.predict(features(problem, rows)), dtype=float)
        return out

    loss = deviance(problem.target[problem.validation], predict(problem.validation))
    return Fitted(predict, loss)


def space(trial: Any) -> dict[str, Any]:
    return {
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "leaves": trial.suggest_int("leaves", 2, 16, log=True),
        "rounds": trial.suggest_int("rounds", 20, 500, log=True),
        "min_leaf": trial.suggest_int("min_leaf", 3, 30, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "l2": trial.suggest_float("l2", 1e-3, 10.0, log=True),
    }


def fit(problem: Problem, name: str, p: Params | None = None, seed: int = 0) -> Fitted:
    if name in ("poisson", "negative_binomial"):
        return _glm(problem, name)
    if name == "lightgbm_poisson":
        if p is None:
            raise ValueError("lightgbm_poisson needs its settings")
        return _lightgbm(problem, p, seed)
    raise ValueError(f"unknown count model {name!r}")


def search(
    problem: Problem,
    *,
    trials: int = TRIALS,
    random_trials: int = TRIALS_RANDOM,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
) -> dict[str, Any]:
    """LightGBM: TPE on the validation deviance (seed 0), then the refit seeds."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    history: list[dict[str, Any]] = []

    def objective(trial: Any) -> float:
        params = space(trial)
        found = fit(problem, "lightgbm_poisson", params, 0)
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
            "seed": s,
            "validation_loss": fit(problem, "lightgbm_poisson", best["params"], s).validation_loss,
        }
        for s in seeds
    ]
    mean = float(np.mean([r["validation_loss"] for r in refits]))
    return {"best": best["params"], "validation_loss": mean, "trials": history, "refits": refits}


def basic_deviances(problem: Problem) -> dict[str, float]:
    rows = problem.validation
    return {k: deviance(problem.target[rows], v[rows]) for k, v in problem.basic.items()}


def is_count(problem: Problem) -> bool:
    target = problem.target
    return bool(
        np.all(target >= 0)
        and np.all(np.equal(np.mod(target, 1), 0))
        and not math.isnan(target.sum())
    )
