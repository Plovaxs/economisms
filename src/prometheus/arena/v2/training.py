"""Fitting one network: mini-batches, clipped gradients, early stopping, and a record of the run.

The validation loss is the one the study scores: squared error of the standardised target (the error
over the series' training variance), or the Brier score of a classification.
"""

from __future__ import annotations

import copy
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
from torch import nn

from prometheus.arena.v2.networks import Hybrid, Network
from prometheus.arena.v2.problems import Problem, Scaled

CLIP = 1.0


@dataclass(frozen=True, slots=True)
class Settings:
    learning_rate: float = 3e-3
    weight_decay: float = 1e-4
    batch: int = 64
    optimizer: Literal["adam", "adamw"] = "adamw"
    max_epochs: int = 100
    patience: int = 15


@dataclass(frozen=True)
class Split:
    x: torch.Tensor
    s: torch.Tensor
    y: torch.Tensor

    def __len__(self) -> int:
        return len(self.y)


@dataclass
class Run:
    model: Network
    validation_loss: float
    best_epoch: int
    """1 is the first pass over the training samples."""
    epochs: int
    stop: Literal["patience", "epoch_limit", "diverged"]
    steps: int
    seconds: float
    history: list[dict[str, float]]

    def record(self) -> dict[str, Any]:
        return {
            "validation_loss": self.validation_loss,
            "best_epoch": self.best_epoch,
            "epochs": self.epochs,
            "stop": self.stop,
            "steps": self.steps,
            "seconds": self.seconds,
        }


def take(problem: Problem, data: Scaled, rows: np.ndarray, lookback: int) -> Split:
    if lookback not in problem.lookbacks and lookback > problem.max_lookback:
        raise ValueError(f"{problem.name}: no window of {lookback}")
    return Split(
        torch.from_numpy(data.x[rows, -lookback:].copy()),
        torch.from_numpy(data.static[rows].copy()),
        torch.from_numpy(data.y[rows].copy()),
    )


@torch.no_grad()
def predict(model: Network, split: Split, *, classification: bool) -> np.ndarray:
    """Standardised forecasts, or probabilities."""
    model.eval()
    out = torch.cat(
        [model(split.x[i : i + 2048], split.s[i : i + 2048]) for i in range(0, len(split), 2048)]
    )
    if classification:
        out = torch.sigmoid(out)
    result: np.ndarray = out.double().numpy()
    return result


def loss_of(prediction: np.ndarray, split: Split) -> float:
    return float(np.mean((prediction - split.y.double().numpy()) ** 2))


def _optimizer(model: nn.Module, settings: Settings) -> torch.optim.Optimizer:
    """Weight decay is not applied to the circuit's angles: pulling an angle to zero is not a
    smaller model."""
    angles = [p for n, p in model.named_parameters() if n == "weights" and p.requires_grad]
    others = [p for n, p in model.named_parameters() if n != "weights" and p.requires_grad]
    groups = [{"params": others, "weight_decay": settings.weight_decay}]
    if angles:
        groups.append({"params": angles, "weight_decay": 0.0})
    kind = torch.optim.AdamW if settings.optimizer == "adamw" else torch.optim.Adam
    return kind(groups, lr=settings.learning_rate)


def fit(
    build: Callable[[], Network],
    train: Split,
    validation: Split,
    settings: Settings,
    *,
    classification: bool,
    seed: int,
) -> Run:
    start = time.perf_counter()
    torch.manual_seed(seed)
    model = build()
    order = torch.Generator().manual_seed(seed)
    optimizer = _optimizer(model, settings)
    trainable = [p for p in model.parameters() if p.requires_grad]

    best, best_state, best_epoch, stale = math.inf, None, 0, 0
    stop: Literal["patience", "epoch_limit", "diverged"] = "epoch_limit"
    history: list[dict[str, float]] = []
    steps = 0
    for epoch in range(1, settings.max_epochs + 1):
        model.train()
        total, norms = 0.0, []
        shuffled = torch.randperm(len(train), generator=order)
        for rows in torch.split(shuffled, settings.batch):
            optimizer.zero_grad()
            loss = model.loss(
                train.x[rows], train.s[rows], train.y[rows], classification=classification
            )
            loss.backward()  # type: ignore[no-untyped-call]
            norms.append(float(torch.nn.utils.clip_grad_norm_(trainable, CLIP)))
            optimizer.step()
            total += float(loss.detach()) * len(rows)
            steps += 1
        score = loss_of(predict(model, validation, classification=classification), validation)
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": total / len(train),
                "validation_loss": score,
                "gradient_norm": float(np.mean(norms)),
                "gradient_norm_max": float(np.max(norms)),
                "parameter_norm": math.sqrt(sum(float(p.detach().pow(2).sum()) for p in trainable)),
            }
        )
        if not (math.isfinite(score) and math.isfinite(total)):
            stop = "diverged"
            break
        if score < best:
            best, best_epoch, stale = score, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= settings.patience:
                stop = "patience"
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return Run(
        model=model,
        validation_loss=best,
        best_epoch=best_epoch,
        epochs=len(history),
        stop=stop,
        steps=steps,
        seconds=time.perf_counter() - start,
        history=history,
    )


@torch.no_grad()
def diagnostics(model: Network, split: Split, *, classification: bool) -> dict[str, float]:
    """What a fitted network does on a sample: does its forecast move, and are its units alive?"""
    dead: list[float] = []
    saturated: list[float] = []

    def watch(module: nn.Module, _: Any, output: torch.Tensor) -> None:
        if isinstance(module, nn.ReLU):
            flat = output.reshape(len(output), -1) if output.ndim > 1 else output[:, None]
            dead.append(float((flat.abs().amax(dim=0) == 0).float().mean()))
        else:
            saturated.append(float((output.abs() > 0.99).float().mean()))

    hooks = [
        m.register_forward_hook(watch) for m in model.modules() if isinstance(m, nn.ReLU | nn.Tanh)
    ]
    prediction = predict(model, split, classification=classification)
    for hook in hooks:
        hook.remove()
    if isinstance(model, Hybrid) and model.ablation != "no_bottleneck":
        squeezed = model.squeeze(model.encoder(split.x))
        saturated.append(float((squeezed.abs() > 0.99).float().mean()))
    target = split.y.double().numpy()
    residual = target - prediction
    out = {
        "prediction_std": float(prediction.std()),
        "target_std": float(target.std()),
        "residual_mean": float(residual.mean()),
        "residual_p05": float(np.quantile(residual, 0.05)),
        "residual_p95": float(np.quantile(residual, 0.95)),
    }
    if dead:
        out["dead_relu_fraction"] = float(np.mean(dead))
    if saturated:
        out["saturated_tanh_fraction"] = float(np.mean(saturated))
    return out
