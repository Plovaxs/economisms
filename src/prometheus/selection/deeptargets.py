"""The second arena's networks trained for a count (T13) or a quantile (T16) target.

The arena scores regressions and binary classifications only, and its code is the code that
produced its results, so it is not changed. This module builds the same networks
(`arena.v2.networks.build`) from the same search space (`arena.v2.models.space`), with the same
input scaling (`problems.scaled`), optimiser (`training._optimizer`: no weight decay on circuit
angles), gradient clipping and early stopping, and trains them on another loss:

- count: the network's output is the log of the Poisson mean, trained by the Poisson negative log
  likelihood on the raw counts; early stopping and the score use the mean Poisson deviance
  (`countmodels.deviance`, forecasts floored at 0.1);
- quantile: one network per level, its output in the target's standardised units, trained and
  stopped by the pinball loss at that level (scored in the target's own units).

DeepAR is left out: its loss is a Gaussian likelihood of the whole window, which is neither a
count nor a quantile model. The hybrids take the arena's ablations, so their controls are the same.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F

from prometheus.arena.v2 import models, networks, training
from prometheus.arena.v2.networks import Ablation
from prometheus.arena.v2.problems import Problem, scaled
from prometheus.selection import countmodels, evt

Target = Literal["count", "quantile"]
SAMPLER_SEED = 100
TRIALS_RANDOM, TRIALS = 15, 30
MAX_EPOCHS, PATIENCE = 150, 15
SEEDS = (0, 1, 2, 3, 4)
LEFT_OUT = {
    "deepar": "its loss is a Gaussian likelihood of the window, not a count or quantile loss"
}


def networks_for(problem: Problem) -> tuple[str, ...]:
    """The arena's networks and hybrids that can read the problem, DeepAR excepted."""
    deep = tuple(
        n
        for n in networks.DEEP
        if n not in LEFT_OUT
        and (problem.target_channel is not None or n not in networks.NEEDS_TARGET_HISTORY)
    )
    return (*deep, *networks.HYBRIDS)


def pinball_tensor(y: torch.Tensor, q: torch.Tensor, level: float) -> torch.Tensor:
    diff = y - q
    return torch.maximum(level * diff, (level - 1.0) * diff).mean()


@dataclass
class Fitted:
    predict: Callable[[np.ndarray], np.ndarray]
    """Rows -> the Poisson mean (count) or the quantile in the target's units (quantile)."""
    validation_loss: float
    record: dict[str, Any] = field(default_factory=dict)


def fit(
    problem: Problem,
    name: str,
    params: dict[str, Any],
    seed: int,
    *,
    target: Target,
    level: float | None = None,
    ablation: Ablation = "trainable",
    max_epochs: int = MAX_EPOCHS,
    patience: int = PATIENCE,
) -> Fitted:
    if name not in networks_for(problem):
        raise ValueError(
            f"{name}: not a network for this problem ({LEFT_OUT.get(name, 'unknown')})"
        )
    if problem.kind != "regression":
        raise ValueError(f"{problem.name}: a count or quantile panel is built as a regression")
    if (target == "quantile") != (level is not None):
        raise ValueError("a quantile target needs its level, and only a quantile target has one")
    if target == "count" and np.any(problem.target < 0):
        raise ValueError(f"{problem.name}: counts cannot be negative")
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    data = scaled(problem)
    lookback = int(params["lookback"])
    shape = networks.Shape(
        lookback, problem.n_channels, data.static.shape[1], problem.target_channel
    )
    model = networks.build(name, shape, params, ablation=ablation)
    settings = training.Settings(
        learning_rate=float(params["learning_rate"]),
        weight_decay=float(params["weight_decay"]),
        batch=int(params["batch"]),
        optimizer=params["optimizer"],
        max_epochs=max_epochs,
        patience=patience,
    )
    optimizer = training._optimizer(model, settings)
    raw = torch.tensor(problem.target, dtype=torch.float32)

    def take(rows: np.ndarray) -> training.Split:
        return training.take(problem, data, rows, lookback)

    train = take(problem.train)
    train_raw = raw[torch.from_numpy(problem.train)]

    def objective(out: torch.Tensor, rows: torch.Tensor, scaled_y: torch.Tensor) -> torch.Tensor:
        if target == "count":
            return F.poisson_nll_loss(out, train_raw[rows], log_input=True, full=False)
        assert level is not None  # noqa: S101
        return pinball_tensor(scaled_y, out, level)

    def outputs(rows: np.ndarray) -> np.ndarray:
        model.eval()
        part = take(rows)
        with torch.no_grad():
            out = torch.cat(
                [
                    model(part.x[i : i + 2048], part.s[i : i + 2048])
                    for i in range(0, len(part), 2048)
                ]
            )
        result: np.ndarray = out.double().numpy()
        return result

    def natural(rows: np.ndarray) -> np.ndarray:
        out = outputs(rows)
        if target == "count":
            mean: np.ndarray = np.exp(np.clip(out, -20.0, 20.0))
            return mean
        quantile: np.ndarray = out * data.scale[rows] + data.center[rows]
        return quantile

    def score(rows: np.ndarray) -> float:
        forecast = natural(rows)
        if target == "count":
            return countmodels.deviance(problem.target[rows], forecast)
        assert level is not None  # noqa: S101
        return evt.pinball(problem.target[rows], forecast, level)

    best, best_state, best_epoch, waited, epoch = math.inf, None, 0, 0, 0
    stop = "epoch_limit"
    start = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = torch.randperm(len(train), generator=generator)
        for rows in torch.split(order, settings.batch):
            optimizer.zero_grad()
            loss = objective(model(train.x[rows], train.s[rows]), rows, train.y[rows])
            if not torch.isfinite(loss):
                stop = "diverged"
                break
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(model.parameters(), training.CLIP)
            optimizer.step()
        if stop == "diverged":
            break
        current = score(problem.validation)
        if current < best - 1e-12:
            best, best_epoch, waited = current, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= patience:
                stop = "patience"
                break
    record = {"epochs": epoch, "stop": stop, "seconds": time.perf_counter() - start}
    if best_state is None:
        return Fitted(natural, math.inf, record)
    model.load_state_dict(best_state)
    record |= {"best_epoch": best_epoch, "parameters": networks.count_parameters(model)[0]}
    return Fitted(natural, best, record)


def search(
    problem: Problem,
    name: str,
    *,
    target: Target,
    level: float | None = None,
    trials: int = TRIALS,
    random_trials: int = TRIALS_RANDOM,
    seeds: Sequence[int] = SEEDS,
    max_epochs: int = MAX_EPOCHS,
    patience: int = PATIENCE,
) -> dict[str, Any]:
    """The arena's search space and sampler on this loss, then the refit seeds (validation only)."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    history: list[dict[str, Any]] = []

    def objective(trial: Any) -> float:
        params = models.space(trial, problem, name)
        found = fit(
            problem,
            name,
            params,
            0,
            target=target,
            level=level,
            max_epochs=max_epochs,
            patience=patience,
        )
        history.append(
            {
                "number": trial.number,
                "params": params,
                "validation_loss": found.validation_loss,
                **found.record,
            }
        )
        return found.validation_loss

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=SAMPLER_SEED, n_startup_trials=random_trials),
    )
    study.optimize(objective, n_trials=trials)
    finite = [h for h in history if math.isfinite(h["validation_loss"])]
    if not finite:
        raise ValueError(f"{problem.name}/{name}: every trial failed")
    best = min(finite, key=lambda h: h["validation_loss"])
    refits = []
    for seed in seeds:
        found = fit(
            problem,
            name,
            best["params"],
            seed,
            target=target,
            level=level,
            max_epochs=max_epochs,
            patience=patience,
        )
        refits.append({"seed": seed, "validation_loss": found.validation_loss, **found.record})
    return {
        "name": name,
        "target": target,
        "level": level,
        "best": best["params"],
        "validation_loss": float(np.mean([r["validation_loss"] for r in refits])),
        "trials": history,
        "refits": refits,
    }
