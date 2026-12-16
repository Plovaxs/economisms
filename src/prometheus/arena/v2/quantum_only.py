"""The models that see four principal components: the circuit-only models and the classical models
they are compared with on the same compressed inputs."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

from prometheus.arena.v2.classical import SUBSAMPLE, Fitted, Sample, design
from prometheus.arena.v2.problems import Problem, Scaled
from prometheus.quantum.statevector import feature_map_states

COMPONENTS = 4


def components(problem: Problem, data: Scaled, lookback: int) -> np.ndarray:
    """(n, 4) principal components of the flattened inputs, fitted on training samples only and
    scaled to unit variance on them. A problem with fewer inputs keeps what it has, padded."""
    every = design(problem, data, np.arange(len(problem.target)), lookback)
    train = every[problem.train]
    mean = train.mean(axis=0)
    _, _, directions = np.linalg.svd(train - mean, full_matrices=False)
    kept = directions[:COMPONENTS].copy()
    for row in kept:
        row *= np.sign(row[np.argmax(np.abs(row))]) or 1.0
    scores = (every - mean) @ kept.T
    spread = scores[problem.train].std(axis=0)
    scores = scores / np.where(spread > 1e-12, spread, 1.0)
    if scores.shape[1] < COMPONENTS:
        scores = np.pad(scores, ((0, 0), (0, COMPONENTS - scores.shape[1])))
    result: np.ndarray = scores
    return result


def _states(x: np.ndarray, width: float) -> np.ndarray:
    angles = torch.from_numpy(np.ascontiguousarray(width * x)).float()
    states: np.ndarray = feature_map_states(angles).numpy().astype(np.complex128)
    return states


def fidelity(left: np.ndarray, right: np.ndarray, width: float) -> np.ndarray:
    """|<phi(left)|phi(right)>|^2 for every pair."""
    overlap = _states(left, width).conj() @ _states(right, width).T
    result: np.ndarray = np.abs(overlap) ** 2
    return result


def quantum_kernel(
    p: Mapping[str, Any], train: Sample, *, classification: bool, seed: int
) -> Fitted:
    """Kernel ridge regression on the fidelity of a quantum feature map."""
    x, y = train.x, train.y.astype(np.float64)
    if len(y) > SUBSAMPLE:
        rows = np.sort(np.random.default_rng(seed).choice(len(y), SUBSAMPLE, replace=False))
        x, y = x[rows], y[rows]
    width, mean = float(p["width"]), float(y.mean())
    gram = fidelity(x, x, width)
    weights = np.linalg.solve(gram + float(p["alpha"]) * np.eye(len(y)), y - mean)

    def predict(new: np.ndarray) -> np.ndarray:
        out: np.ndarray = fidelity(new, x, width) @ weights + mean
        return np.clip(out, 0.0, 1.0) if classification else out

    return Fitted(predict, len(y))
