"""Global machine-learning models: one fit on the training samples of every series of a problem.

Their inputs are what the networks read, flattened: the standardised window and the calendar of the
target month. Targets are standardised per series, and forecasts are returned in the same units.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import ElasticNet, Lasso, LogisticRegression, Ridge
from sklearn.svm import SVC, SVR

from prometheus.arena.v2.problems import Problem, Scaled

Params = Mapping[str, Any]
Predictor = Callable[[np.ndarray], np.ndarray]
SUBSAMPLE = 4000
"""SVR and kernel ridge learn from at most this many samples: their cost grows with its square."""
BOOSTING_ROUNDS = 3000
BOOSTING_PATIENCE = 50

MODELS = (
    "ridge",
    "lasso",
    "elastic_net",
    "random_forest",
    "extra_trees",
    "gradient_boosting",
    "xgboost",
    "lightgbm",
    "catboost",
    "svr",
    "kernel_ridge",
)
STOCHASTIC = frozenset(
    {
        "random_forest",
        "extra_trees",
        "gradient_boosting",
        "xgboost",
        "lightgbm",
        "catboost",
        "svr",
        "kernel_ridge",
    }
)


def design(problem: Problem, data: Scaled, rows: np.ndarray, lookback: int) -> np.ndarray:
    window = data.x[rows, -lookback:].reshape(len(rows), -1)
    result: np.ndarray = np.concatenate([window, data.static[rows]], axis=1).astype(np.float64)
    return result


@dataclass(frozen=True)
class Sample:
    x: np.ndarray
    y: np.ndarray


@dataclass(frozen=True)
class Fitted:
    predict: Predictor
    parameters: int
    """Numbers the fitted model holds: coefficients, or tree nodes, or support values."""


def _subsample(train: Sample, seed: int) -> Sample:
    if len(train.y) <= SUBSAMPLE:
        return train
    rows = np.sort(np.random.default_rng(seed).choice(len(train.y), SUBSAMPLE, replace=False))
    return Sample(train.x[rows], train.y[rows])


def _linear(name: str, p: Params, train: Sample, classification: bool, seed: int) -> Fitted:
    if classification:
        ratio = {"ridge": 0.0, "lasso": 1.0}.get(name, float(p.get("l1_ratio", 0.5)))
        model = LogisticRegression(
            C=1.0 / float(p["alpha"]),
            l1_ratio=ratio,
            solver="saga",
            max_iter=4000,
            random_state=seed,
        )
    elif name == "ridge":
        model = Ridge(alpha=float(p["alpha"]))
    elif name == "lasso":
        model = Lasso(alpha=float(p["alpha"]), max_iter=20000)
    else:
        model = ElasticNet(alpha=float(p["alpha"]), l1_ratio=float(p["l1_ratio"]), max_iter=20000)
    model.fit(train.x, train.y)
    size = int(np.count_nonzero(model.coef_)) + 1
    if classification:
        return Fitted(lambda x: model.predict_proba(x)[:, 1], size)
    return Fitted(model.predict, size)


def _forest(name: str, p: Params, train: Sample, classification: bool, seed: int) -> Fitted:
    kinds = {
        ("random_forest", False): RandomForestRegressor,
        ("random_forest", True): RandomForestClassifier,
        ("extra_trees", False): ExtraTreesRegressor,
        ("extra_trees", True): ExtraTreesClassifier,
    }
    model = kinds[name, classification](
        n_estimators=int(p["trees"]),
        max_depth=int(p["max_depth"]),
        min_samples_leaf=int(p["min_leaf"]),
        max_features=float(p["max_features"]),
        random_state=seed,
        n_jobs=1,
    )
    model.fit(train.x, train.y)
    size = int(sum(tree.tree_.node_count for tree in model.estimators_))
    if classification:
        return Fitted(lambda x: model.predict_proba(x)[:, 1], size)
    return Fitted(model.predict, size)


def _gradient_boosting(p: Params, train: Sample, classification: bool, seed: int) -> Fitted:
    kind = HistGradientBoostingClassifier if classification else HistGradientBoostingRegressor
    model = kind(
        learning_rate=float(p["learning_rate"]),
        max_iter=int(p["rounds"]),
        max_leaf_nodes=int(p["leaves"]),
        min_samples_leaf=int(p["min_leaf"]),
        l2_regularization=float(p["l2"]),
        early_stopping=False,
        random_state=seed,
    )
    model.fit(train.x, train.y)
    size = int(sum(len(tree.nodes) for stage in model._predictors for tree in stage))
    if classification:
        return Fitted(lambda x: model.predict_proba(x)[:, 1], size)
    return Fitted(model.predict, size)


def _xgboost(
    p: Params, train: Sample, validation: Sample, classification: bool, seed: int
) -> Fitted:
    import xgboost

    kind = xgboost.XGBClassifier if classification else xgboost.XGBRegressor
    model = kind(
        n_estimators=BOOSTING_ROUNDS,
        early_stopping_rounds=BOOSTING_PATIENCE,
        learning_rate=float(p["learning_rate"]),
        max_depth=int(p["max_depth"]),
        min_child_weight=float(p["min_child_weight"]),
        subsample=float(p["subsample"]),
        colsample_bytree=float(p["colsample"]),
        reg_lambda=float(p["l2"]),
        random_state=seed,
        n_jobs=1,
    )
    model.fit(train.x, train.y, eval_set=[(validation.x, validation.y)], verbose=False)
    size = int(len(model.get_booster().trees_to_dataframe()))
    if classification:
        return Fitted(lambda x: model.predict_proba(x)[:, 1], size)
    return Fitted(model.predict, size)


def _lightgbm(
    p: Params, train: Sample, validation: Sample, classification: bool, seed: int
) -> Fitted:
    import lightgbm

    kind = lightgbm.LGBMClassifier if classification else lightgbm.LGBMRegressor
    model = kind(
        n_estimators=BOOSTING_ROUNDS,
        learning_rate=float(p["learning_rate"]),
        num_leaves=int(p["leaves"]),
        min_child_samples=int(p["min_leaf"]),
        subsample=float(p["subsample"]),
        subsample_freq=1,
        colsample_bytree=float(p["colsample"]),
        reg_lambda=float(p["l2"]),
        random_state=seed,
        n_jobs=1,
        verbosity=-1,
    )
    model.fit(
        train.x,
        train.y,
        eval_set=[(validation.x, validation.y)],
        callbacks=[lightgbm.early_stopping(BOOSTING_PATIENCE, verbose=False)],
    )
    dumped = model.booster_.dump_model()["tree_info"]
    size = int(sum(2 * tree["num_leaves"] - 1 for tree in dumped))
    if classification:
        return Fitted(lambda x: np.asarray(model.predict_proba(x))[:, 1], size)
    return Fitted(lambda x: np.asarray(model.predict(x)), size)


def _catboost(
    p: Params, train: Sample, validation: Sample, classification: bool, seed: int
) -> Fitted:
    import catboost

    kind = catboost.CatBoostClassifier if classification else catboost.CatBoostRegressor
    model = kind(
        iterations=BOOSTING_ROUNDS,
        learning_rate=float(p["learning_rate"]),
        depth=int(p["max_depth"]),
        l2_leaf_reg=float(p["l2"]),
        random_seed=seed,
        thread_count=1,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(
        train.x,
        train.y,
        eval_set=(validation.x, validation.y),
        early_stopping_rounds=BOOSTING_PATIENCE,
    )
    size = int(model.tree_count_ * 2 ** int(p["max_depth"]))
    if classification:
        return Fitted(lambda x: model.predict_proba(x)[:, 1], size)
    return Fitted(model.predict, size)


def _kernel(name: str, p: Params, train: Sample, classification: bool, seed: int) -> Fitted:
    part = _subsample(train, seed)
    if name == "svr":
        if classification:
            machine = SVC(
                C=float(p["c"]), gamma=float(p["gamma"]), probability=True, random_state=seed
            )
            machine.fit(part.x, part.y)
            return Fitted(lambda x: machine.predict_proba(x)[:, 1], int(machine.n_support_.sum()))
        regressor = SVR(C=float(p["c"]), gamma=float(p["gamma"]), epsilon=float(p["epsilon"]))
        regressor.fit(part.x, part.y)
        return Fitted(regressor.predict, len(regressor.support_))
    ridge = KernelRidge(alpha=float(p["alpha"]), kernel="rbf", gamma=float(p["gamma"]))
    mean = float(part.y.mean())
    ridge.fit(part.x, part.y - mean)
    if classification:
        return Fitted(lambda x: np.clip(ridge.predict(x) + mean, 0.0, 1.0), len(part.y))
    return Fitted(lambda x: ridge.predict(x) + mean, len(part.y))


def fit(
    name: str,
    p: Params,
    train: Sample,
    validation: Sample,
    *,
    classification: bool,
    seed: int,
) -> Fitted:
    """Fit on `train`; `validation` only stops the boosting rounds."""
    y_train = train.y.astype(int) if classification else train.y.astype(np.float64)
    train = Sample(train.x, y_train)
    validation = Sample(
        validation.x,
        validation.y.astype(int) if classification else validation.y.astype(np.float64),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.filterwarnings("ignore", message=".*probability.*", category=FutureWarning)
        warnings.filterwarnings("ignore", message=".*feature names.*")
        if name in ("ridge", "lasso", "elastic_net"):
            return _linear(name, p, train, classification, seed)
        if name in ("random_forest", "extra_trees"):
            return _forest(name, p, train, classification, seed)
        if name == "gradient_boosting":
            return _gradient_boosting(p, train, classification, seed)
        if name == "xgboost":
            return _xgboost(p, train, validation, classification, seed)
        if name == "lightgbm":
            return _lightgbm(p, train, validation, classification, seed)
        if name == "catboost":
            return _catboost(p, train, validation, classification, seed)
        if name in ("svr", "kernel_ridge"):
            return _kernel(name, p, train, classification, seed)
    raise ValueError(f"unknown model {name!r}")
