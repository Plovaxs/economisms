"""Fit one arena model on one task.

Every model is fitted on the training samples only and chooses its settings (learning rate, epoch,
penalty, kernel width) by its loss on the validation samples. The test samples are predicted once,
with the chosen setting, and never looked at before that. All trained networks get the same budget:
the same learning rates, the same epoch limit, the same patience, the same weight decay.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from prometheus.arena.models import N_QUBITS, ModelSpec
from prometheus.arena.tasks import Split, Task
from prometheus.quantum.statevector import feature_map_states, fidelity_kernel

LEARNING_RATES = (0.03, 0.01, 0.003)
WEIGHT_DECAY = 1e-4
KERNEL_PENALTIES = (0.001, 0.01, 0.1, 1.0, 10.0)
KERNEL_WIDTHS = (0.25, 0.5, 1.0, 2.0, 4.0)
RIDGE_PENALTIES = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
LOGISTIC_PENALTIES = (0.1, 1.0, 10.0, 100.0, 1000.0)


@dataclass(frozen=True, slots=True)
class Prepared:
    """A task's inputs in the three views the models read, standardised on the training samples."""

    views: Mapping[str, Mapping[str, np.ndarray]]
    """view -> part ('train' / 'validation' / 'test') -> array."""
    targets: Mapping[str, np.ndarray]
    naive: Mapping[str, np.ndarray]
    target_mean: float
    target_scale: float
    kind: str


@dataclass(frozen=True, slots=True)
class Fit:
    validation: np.ndarray
    """Predictions in the target's own units (probabilities for classification)."""
    test: np.ndarray
    n_parameters: int
    seconds: float
    setting: str
    state: Mapping[str, torch.Tensor] | None = None
    """A neural model's chosen weights, so that its predictions can be recomputed elsewhere."""


def prepare(task: Task, split: Split) -> Prepared:
    parts = {"train": split.train, "validation": split.validation, "test": split.test}
    train_inputs = task.inputs[split.train]
    mean = train_inputs.mean(axis=(0, 1))
    scale = train_inputs.std(axis=(0, 1))
    scale[scale == 0.0] = 1.0
    sequences = {name: (task.inputs[idx] - mean) / scale for name, idx in parts.items()}
    flat = {name: values.reshape(len(values), -1) for name, values in sequences.items()}

    # Four principal components of the training inputs, each scaled to unit variance there.
    centre = flat["train"].mean(axis=0)
    _, _, components = np.linalg.svd(flat["train"] - centre, full_matrices=False)
    basis = components[:N_QUBITS].T
    spread = ((flat["train"] - centre) @ basis).std(axis=0)
    spread[spread == 0.0] = 1.0
    compressed = {name: (values - centre) @ basis / spread for name, values in flat.items()}

    targets = {name: task.targets[idx] for name, idx in parts.items()}
    if task.kind == "classification":
        rate = float(targets["train"].mean())
        naive = {name: np.full(len(idx), rate) for name, idx in parts.items()}
        target_mean, target_scale = 0.0, 1.0
    else:
        naive = {name: task.naive[idx] for name, idx in parts.items()}
        target_mean = float(targets["train"].mean())
        target_scale = float(targets["train"].std()) or 1.0
    return Prepared(
        views={"flat": flat, "sequence": sequences, "compressed": compressed},
        targets=targets,
        naive=naive,
        target_mean=target_mean,
        target_scale=target_scale,
        kind=task.kind,
    )


def _mse(prediction: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean((prediction - target) ** 2))


def _fit_naive(data: Prepared) -> Fit:
    return Fit(data.naive["validation"], data.naive["test"], 0, 0.0, "fixed rule")


def _fit_ridge(data: Prepared, view: str) -> Fit:
    start = time.perf_counter()
    x = data.views[view]
    y = data.targets["train"]
    centre = x["train"].mean(axis=0)
    design = x["train"] - centre
    gram = design.T @ design
    moment = design.T @ (y - y.mean())
    best: tuple[float, float, np.ndarray] | None = None
    for penalty in RIDGE_PENALTIES:
        weights = np.linalg.solve(gram + penalty * np.eye(gram.shape[0]), moment)
        prediction = (x["validation"] - centre) @ weights + y.mean()
        score = _mse(prediction, data.targets["validation"])
        if best is None or score < best[0]:
            best = (score, penalty, weights)
    if best is None:
        raise ValueError("no setting gave a finite validation loss")
    _, penalty, weights = best
    return Fit(
        (x["validation"] - centre) @ weights + y.mean(),
        (x["test"] - centre) @ weights + y.mean(),
        len(weights) + 1,
        time.perf_counter() - start,
        f"penalty {penalty:g}",
    )


def _fit_logistic(data: Prepared, view: str) -> Fit:
    start = time.perf_counter()
    x = {name: torch.tensor(v, dtype=torch.float64) for name, v in data.views[view].items()}
    y = torch.tensor(data.targets["train"], dtype=torch.float64)
    width = x["train"].shape[1]
    best: tuple[float, float, np.ndarray, np.ndarray] | None = None
    for penalty in LOGISTIC_PENALTIES:
        weights = torch.zeros(width + 1, dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.LBFGS([weights], max_iter=200, line_search_fn="strong_wolfe")

        def closure(
            w: torch.Tensor = weights,
            lam: float = penalty,
            opt: torch.optim.Optimizer = optimizer,
        ) -> torch.Tensor:
            opt.zero_grad()
            logits = x["train"] @ w[:-1] + w[-1]
            loss = nn.functional.binary_cross_entropy_with_logits(logits, y)
            loss = loss + lam * w[:-1].square().sum() / (2 * len(y))
            loss.backward()  # type: ignore[no-untyped-call]
            return loss

        optimizer.step(closure)  # type: ignore[no-untyped-call]
        with torch.no_grad():
            predictions = {
                name: torch.sigmoid(x[name] @ weights[:-1] + weights[-1]).numpy()
                for name in ("validation", "test")
            }
        score = _mse(predictions["validation"], data.targets["validation"])
        if best is None or score < best[0]:
            best = (score, penalty, predictions["validation"], predictions["test"])
    if best is None:
        raise ValueError("no setting gave a finite validation loss")
    _, penalty, validation, test = best
    return Fit(validation, test, width + 1, time.perf_counter() - start, f"penalty {penalty:g}")


def _rbf(left: np.ndarray, right: np.ndarray, width: float) -> np.ndarray:
    squared = (
        (left**2).sum(axis=1)[:, None] + (right**2).sum(axis=1)[None, :] - 2.0 * left @ right.T
    )
    gram: np.ndarray = np.exp(-width * np.maximum(squared, 0.0) / left.shape[1])
    return gram


def _quantum(left: np.ndarray, right: np.ndarray, width: float) -> np.ndarray:
    states = [
        feature_map_states(torch.tensor(values * width, dtype=torch.float32))
        for values in (left, right)
    ]
    return fidelity_kernel(states[0], states[1]).double().numpy()


def _fit_kernel(data: Prepared, view: str, *, quantum: bool) -> Fit:
    start = time.perf_counter()
    kernel = _quantum if quantum else _rbf
    x = data.views[view]
    y = data.targets["train"]
    offset = float(y.mean())
    best: tuple[float, str, np.ndarray, np.ndarray] | None = None
    for width in KERNEL_WIDTHS:
        gram = kernel(x["train"], x["train"], width)
        validation_gram = kernel(x["validation"], x["train"], width)
        test_gram = None
        for penalty in KERNEL_PENALTIES:
            dual = np.linalg.solve(gram + penalty * np.eye(len(y)), y - offset)
            validation = validation_gram @ dual + offset
            if data.kind == "classification":
                validation = np.clip(validation, 0.0, 1.0)
            score = _mse(validation, data.targets["validation"])
            if best is None or score < best[0]:
                if test_gram is None:
                    test_gram = kernel(x["test"], x["train"], width)
                test = test_gram @ dual + offset
                if data.kind == "classification":
                    test = np.clip(test, 0.0, 1.0)
                best = (score, f"width {width:g}, penalty {penalty:g}", validation, test)
    if best is None:
        raise ValueError("no setting gave a finite validation loss")
    _, setting, validation, test = best
    return Fit(validation, test, len(y), time.perf_counter() - start, setting)


def _fit_neural(
    spec: ModelSpec, data: Prepared, *, seed: int, max_epochs: int, patience: int
) -> Fit:
    if spec.build is None:
        raise ValueError(f"{spec.key}: a neural model needs a builder")
    start = time.perf_counter()
    x = {name: torch.tensor(v, dtype=torch.float32) for name, v in data.views[spec.view].items()}
    classification = data.kind == "classification"
    scaled = (data.targets["train"] - data.target_mean) / data.target_scale
    y = torch.tensor(scaled, dtype=torch.float32)
    loss_function: nn.Module = nn.BCEWithLogitsLoss() if classification else nn.MSELoss()
    width = x["train"].shape[-1]

    def natural(raw: torch.Tensor) -> np.ndarray:
        if classification:
            return torch.sigmoid(raw).double().numpy()
        values: np.ndarray = raw.double().numpy() * data.target_scale + data.target_mean
        return values

    best_score = float("inf")
    best: tuple[np.ndarray, np.ndarray, int, str, Mapping[str, torch.Tensor]] | None = None
    for learning_rate in LEARNING_RATES:
        torch.manual_seed(seed)
        model = spec.build(width)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=learning_rate, weight_decay=WEIGHT_DECAY
        )
        run_score, run_state, run_epoch, stale = float("inf"), None, 0, 0
        for epoch in range(max_epochs):
            optimizer.zero_grad()
            loss_function(model(x["train"]), y).backward()
            optimizer.step()
            with torch.no_grad():
                score = _mse(natural(model(x["validation"])), data.targets["validation"])
            if score < run_score:
                run_score, run_state, run_epoch, stale = (
                    score,
                    copy.deepcopy(model.state_dict()),
                    epoch,
                    0,
                )
            else:
                stale += 1
                if stale >= patience:
                    break
        if run_state is None:
            raise ValueError(f"{spec.key}: training never produced a finite validation loss")
        if run_score < best_score:
            model.load_state_dict(run_state)
            with torch.no_grad():
                validation = natural(model(x["validation"]))
                test = natural(model(x["test"]))
            parameters = sum(p.numel() for p in model.parameters())
            setting = f"rate {learning_rate:g}, epoch {run_epoch + 1}"
            best_score, best = run_score, (validation, test, parameters, setting, run_state)
    if best is None:
        raise ValueError("no setting gave a finite validation loss")
    validation, test, parameters, setting, state = best
    return Fit(validation, test, parameters, time.perf_counter() - start, setting, state)


def fit_model(spec: ModelSpec, data: Prepared, *, seed: int, max_epochs: int, patience: int) -> Fit:
    if spec.fitter == "naive":
        return _fit_naive(data)
    if spec.fitter == "linear":
        if data.kind == "classification":
            return _fit_logistic(data, spec.view)
        return _fit_ridge(data, spec.view)
    if spec.fitter in ("rbf_kernel", "quantum_kernel"):
        return _fit_kernel(data, spec.view, quantum=spec.fitter == "quantum_kernel")
    return _fit_neural(spec, data, seed=seed, max_epochs=max_epochs, patience=patience)
