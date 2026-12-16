"""Every competitor, what family it belongs to, what it may be run on and how it is searched.

A learned model is fitted by `fit`: it gets the training samples, may look at the validation samples
only to stop, and returns a function from sample rows to forecasts in the target's own units.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import optuna
import torch

from prometheus.arena.v2 import classical, econometric, networks, quantum_only, training
from prometheus.arena.v2.networks import Ablation
from prometheus.arena.v2.problems import Problem, Scaled

Family = Literal["basic", "econometric", "ml", "deep", "quantum", "hybrid", "compressed"]
Params = Mapping[str, Any]

COMPRESSED = ("ridge_pc4", "xgboost_pc4", "mlp_pc4")
"""Classical models on the same four components the circuit-only models see."""
QUANTUM = ("vqc", "quantum_kernel")
DENSE = frozenset({"mlp", "deep_mlp", "res_mlp", "nbeats", "nhits"})
"""The networks searched up to width 256. The others stop at 128: after the timing pilot, one trial
of a 256-wide convolutional or recurrent network took minutes on a CPU thread."""


def family(name: str) -> Family:
    if name in classical.MODELS:
        return "ml"
    if name in networks.DEEP:
        return "deep"
    if name in networks.HYBRIDS:
        return "hybrid"
    if name in QUANTUM:
        return "quantum"
    if name in COMPRESSED:
        return "compressed"
    if name in (
        *econometric.GARCH,
        "ets",
        "ar",
        "arima",
        "sarima",
        "arimax",
        "var",
        "har_rv",
        "logit",
        "probit",
    ):
        return "econometric"
    return "basic"


def searched_models(problem: Problem) -> tuple[str, ...]:
    """Every model of the problem that goes through the hyperparameter search."""
    deep = tuple(
        n
        for n in networks.DEEP
        if problem.target_channel is not None or n not in networks.NEEDS_TARGET_HISTORY
    )
    return (*classical.MODELS, *deep, *networks.HYBRIDS, *QUANTUM, *COMPRESSED)


@dataclass(frozen=True)
class Outcome:
    predict: Callable[[np.ndarray], np.ndarray]
    parameters: int
    run: training.Run | None = None
    spread: Callable[[np.ndarray], np.ndarray] | None = None
    """The model's own standard deviation of each forecast, in the target's units (DeepAR)."""


def is_network(name: str) -> bool:
    return name in networks.DEEP or name in networks.HYBRIDS or name in ("vqc", "mlp_pc4")


def fit(
    problem: Problem,
    data: Scaled,
    name: str,
    params: Params,
    *,
    seed: int,
    max_epochs: int,
    patience: int,
    ablation: Ablation = "trainable",
) -> Outcome:
    classification = problem.kind == "classification"
    lookback = int(params["lookback"])

    def natural(rows: np.ndarray, forecast: np.ndarray) -> np.ndarray:
        if classification:
            return forecast
        out: np.ndarray = forecast * data.scale[rows] + data.center[rows]
        return out

    if name in QUANTUM or name in COMPRESSED:
        inputs = quantum_only.components(problem, data, lookback)
    elif not is_network(name):
        inputs = classical.design(problem, data, np.arange(len(problem.target)), lookback)

    if not is_network(name):
        train = classical.Sample(inputs[problem.train], data.y[problem.train])
        validation = classical.Sample(inputs[problem.validation], data.y[problem.validation])
        if name == "quantum_kernel":
            fitted = quantum_only.quantum_kernel(
                params, train, classification=classification, seed=seed
            )
        else:
            fitted = classical.fit(
                name.removesuffix("_pc4"),
                params,
                train,
                validation,
                classification=classification,
                seed=seed,
            )
        machine = fitted
        return Outcome(
            lambda rows: natural(rows, np.asarray(machine.predict(inputs[rows]), dtype=float)),
            fitted.parameters,
        )

    if name in ("vqc", "mlp_pc4"):
        shape = networks.Shape(1, quantum_only.COMPONENTS, 0, None)
        compressed = inputs.astype(np.float32)[:, None, :]
        empty = np.zeros((len(compressed), 0), dtype=np.float32)
        view = Scaled(compressed, empty, data.y, data.center, data.scale)
        build_as = "mlp" if name == "mlp_pc4" else "vqc"
    else:
        shape = networks.Shape(
            lookback, problem.n_channels, data.static.shape[1], problem.target_channel
        )
        view, build_as = data, name

    def split(rows: np.ndarray) -> training.Split:
        return training.take(problem, view, rows, shape.lookback)

    settings = training.Settings(
        learning_rate=float(params["learning_rate"]),
        weight_decay=float(params["weight_decay"]),
        batch=int(params["batch"]),
        optimizer=params["optimizer"],
        max_epochs=max_epochs,
        patience=patience,
    )
    run = training.fit(
        lambda: networks.build(build_as, shape, params, ablation=ablation),
        split(problem.train),
        split(problem.validation),
        settings,
        classification=classification,
        seed=seed,
    )
    spread = None
    if isinstance(run.model, networks.DeepAR) and not classification:
        model = run.model

        def spread(rows: np.ndarray) -> np.ndarray:
            part = split(rows)
            model.eval()
            with torch.no_grad():
                sigma = model.distribution(part.x, part.s)[1]
            out: np.ndarray = sigma.double().numpy() * data.scale[rows]
            return out

    return Outcome(
        lambda rows: natural(
            rows, training.predict(run.model, split(rows), classification=classification)
        ),
        networks.count_parameters(run.model)[0],
        run,
        spread,
    )


def _network_space(trial: optuna.Trial, problem: Problem, name: str) -> dict[str, Any]:
    base = name.removeprefix("hybrid_")
    p: dict[str, Any] = {
        "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-7, 1e-2, log=True),
        "batch": trial.suggest_categorical("batch", [32, 64, 128, 256]),
        "optimizer": trial.suggest_categorical("optimizer", ["adam", "adamw"]),
    }
    if name == "vqc":
        p["lookback"] = trial.suggest_categorical("lookback", list(problem.lookbacks))
    else:
        p["lookback"] = trial.suggest_categorical("lookback", list(problem.lookbacks))
        widths = [16, 32, 64, 128, 256] if name in DENSE else [16, 32, 64, 128]
        p["width"] = trial.suggest_categorical("width", widths)
        p["dropout"] = trial.suggest_float("dropout", 0.0, 0.5)
        depths = {
            "mlp": (1, 2),
            "deep_mlp": (3, 4),
            "res_mlp": (1, 4),
            "stacked_lstm": (2, 4),
            "stacked_gru": (2, 4),
            "bigru": (1, 2),
            "cnn": (1, 3),
            "dilated_cnn": (2, 4),
            "tcn": (1, 3),
            "cnn_lstm": (1, 2),
            "cnn_gru": (1, 2),
            "nbeats": (1, 3),
            "nhits": (1, 3),
            "deepar": (1, 2),
            "patchtst": (1, 3),
            "transformer": (1, 3),
            "s4d": (1, 3),
            "ssm_selective": (1, 3),
        }
        if base in depths:
            p["depth"] = trial.suggest_int("depth", *depths[base])
        if base in ("mlp", "deep_mlp", "mlp_pc4"):
            p["activation"] = trial.suggest_categorical("activation", ["tanh", "relu", "gelu"])
        if base in ("cnn", "dilated_cnn", "tcn"):
            p["kernel"] = trial.suggest_categorical("kernel", [2, 3, 5])
        if base in ("transformer", "patchtst", "tft"):
            p["heads"] = trial.suggest_categorical("heads", [2, 4])
        if base == "patchtst":
            p["patch"] = trial.suggest_categorical("patch", [2, 3, 4, 6])
    if name == "vqc" or name.startswith("hybrid_"):
        p["q_layers"] = trial.suggest_categorical("q_layers", [1, 2, 4])
        p["reupload"] = trial.suggest_categorical("reupload", [False, True])
        p["entanglement"] = trial.suggest_categorical("entanglement", ["linear", "ring", "full"])
    if name.startswith("hybrid_"):
        p["n_qubits"] = trial.suggest_categorical("n_qubits", [2, 4, 6, 8])
    return p


def _machine_space(trial: optuna.Trial, problem: Problem, name: str) -> dict[str, Any]:
    p: dict[str, Any] = {"lookback": trial.suggest_categorical("lookback", list(problem.lookbacks))}
    if name in ("ridge", "lasso", "elastic_net"):
        low, high = {"ridge": (1e-4, 1e4), "lasso": (1e-5, 1.0), "elastic_net": (1e-5, 1.0)}[name]
        if problem.kind == "classification":
            low, high = 1e-3, 1e4
        p["alpha"] = trial.suggest_float("alpha", low, high, log=True)
        if name == "elastic_net":
            p["l1_ratio"] = trial.suggest_float("l1_ratio", 0.1, 0.9)
    elif name in ("random_forest", "extra_trees"):
        p["trees"] = trial.suggest_categorical("trees", [200, 500])
        p["max_depth"] = trial.suggest_categorical("max_depth", [4, 8, 12, 24])
        p["min_leaf"] = trial.suggest_int("min_leaf", 1, 50, log=True)
        p["max_features"] = trial.suggest_categorical("max_features", [0.1, 0.3, 0.6, 1.0])
    elif name in ("gradient_boosting", "xgboost", "lightgbm", "catboost"):
        p["learning_rate"] = trial.suggest_float("learning_rate", 0.005, 0.2, log=True)
        p["l2"] = trial.suggest_float("l2", 1e-3, 100.0, log=True)
        if name == "gradient_boosting":
            p["rounds"] = trial.suggest_int("rounds", 25, 1000, log=True)
            p["leaves"] = trial.suggest_int("leaves", 3, 63, log=True)
            p["min_leaf"] = trial.suggest_int("min_leaf", 5, 200, log=True)
        elif name == "lightgbm":
            p["leaves"] = trial.suggest_int("leaves", 3, 63, log=True)
            p["min_leaf"] = trial.suggest_int("min_leaf", 5, 200, log=True)
            p["subsample"] = trial.suggest_float("subsample", 0.5, 1.0)
            p["colsample"] = trial.suggest_float("colsample", 0.3, 1.0)
        else:
            p["max_depth"] = trial.suggest_int("max_depth", 2, 8)
            if name == "xgboost":
                p["min_child_weight"] = trial.suggest_float(
                    "min_child_weight", 1.0, 100.0, log=True
                )
                p["subsample"] = trial.suggest_float("subsample", 0.5, 1.0)
                p["colsample"] = trial.suggest_float("colsample", 0.3, 1.0)
    elif name == "svr":
        p["c"] = trial.suggest_float("c", 1e-2, 1e2, log=True)
        p["gamma"] = trial.suggest_float("gamma", 1e-4, 1.0, log=True)
        p["epsilon"] = trial.suggest_float("epsilon", 0.01, 0.8, log=True)
    elif name == "kernel_ridge":
        p["alpha"] = trial.suggest_float("alpha", 1e-3, 30.0, log=True)
        p["gamma"] = trial.suggest_float("gamma", 1e-5, 1.0, log=True)
    elif name == "quantum_kernel":
        p["width"] = trial.suggest_float("width", 0.05, 3.0, log=True)
        p["alpha"] = trial.suggest_float("alpha", 1e-3, 30.0, log=True)
    else:
        raise ValueError(f"unknown model {name!r}")
    return p


def space(trial: optuna.Trial, problem: Problem, name: str) -> dict[str, Any]:
    """One draw of the model's hyperparameters."""
    if name == "mlp_pc4":
        p = {
            "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-7, 1e-2, log=True),
            "batch": trial.suggest_categorical("batch", [32, 64, 128, 256]),
            "optimizer": trial.suggest_categorical("optimizer", ["adam", "adamw"]),
            "lookback": trial.suggest_categorical("lookback", list(problem.lookbacks)),
            "width": trial.suggest_categorical("width", [16, 32, 64, 128, 256]),
            "depth": trial.suggest_int("depth", 1, 2),
            "dropout": trial.suggest_float("dropout", 0.0, 0.5),
            "activation": trial.suggest_categorical("activation", ["tanh", "relu", "gelu"]),
        }
        return p
    if name in COMPRESSED:
        return _machine_space(trial, problem, name.removesuffix("_pc4"))
    if is_network(name):
        return _network_space(trial, problem, name)
    return _machine_space(trial, problem, name)
