"""Checks that must pass before a result of the second arena counts (protocol section 7).

- `circuit_against_pennylane`: the simulator against PennyLane, over qubits, depths, entanglement;
- `parameter_shift`: the circuit's gradients against the parameter-shift rule;
- `gradient_check`: every network's gradients against central differences, in double precision;
- `memorise`: every network fits a handful of random targets, so no part of it is disconnected;
- `controls`: problems with a known signal (and one with none), for every learned model.

`python -m prometheus.arena.v2.verification` runs them all and writes `results/verification.json`.
"""

from __future__ import annotations

import json
import math
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch

from prometheus.arena.v2 import circuits, measures, models, networks, problems

SHAPE = networks.Shape(lookback=12, channels=3, static=2, target_channel=0)
BASE: dict[str, Any] = {
    "lookback": 12,
    "width": 16,
    "depth": 2,
    "dropout": 0.0,
    "heads": 2,
    "patch": 3,
    "kernel": 3,
    "n_qubits": 4,
    "q_layers": 2,
    "reupload": False,
    "entanglement": "ring",
    "activation": "tanh",
    "learning_rate": 3e-3,
    "weight_decay": 1e-5,
    "batch": 64,
    "optimizer": "adamw",
}
NETWORKS = (*networks.DEEP, *networks.HYBRIDS, "vqc")


def _inputs(name: str, n: int, seed: int) -> tuple[networks.Shape, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    if name == "vqc":
        shape = networks.Shape(1, 4, 0, None)
    else:
        shape = SHAPE
    x = torch.randn(n, shape.lookback, shape.channels, generator=generator, dtype=torch.float64)
    s = torch.randn(n, shape.static, generator=generator, dtype=torch.float64)
    return shape, x, s


def pennylane_state_free(
    angles: np.ndarray, weights: np.ndarray, *, reupload: bool, entanglement: circuits.Entanglement
) -> np.ndarray:
    """The same circuit written with PennyLane's gates."""
    import pennylane as qml

    n = angles.shape[0]
    device = qml.device("default.qubit", wires=n)

    @qml.qnode(device)  # type: ignore[untyped-decorator]
    def run() -> list[Any]:
        for layer in range(weights.shape[0]):
            if layer == 0 or reupload:
                for wire in range(n):
                    qml.RX(angles[wire], wires=wire)
            for wire in range(n):
                phi, theta, omega = weights[layer, wire]
                qml.Rot(phi, theta, omega, wires=wire)
            for control, target in circuits.cnot_pairs(n, entanglement, layer):
                qml.CNOT(wires=[control, target])
        return [qml.expval(qml.PauliZ(w)) for w in range(n)]

    return np.array(run())


def pennylane_template(angles: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """PennyLane's own templates, which our ring circuit without re-uploading should equal."""
    import pennylane as qml

    n = angles.shape[0]
    device = qml.device("default.qubit", wires=n)

    @qml.qnode(device)  # type: ignore[untyped-decorator]
    def run() -> list[Any]:
        qml.AngleEmbedding(angles, wires=range(n), rotation="X")
        qml.StronglyEntanglingLayers(weights, wires=range(n))
        return [qml.expval(qml.PauliZ(w)) for w in range(n)]

    return np.array(run())


def circuit_against_pennylane(draws: int = 3) -> dict[str, float]:
    rng = np.random.default_rng(0)
    worst, worst_template, norm_error, out_of_range, cases = 0.0, 0.0, 0.0, 0.0, 0
    for n in (2, 4, 6, 8):
        for depth in (1, 2, 4):
            for entanglement in circuits.ENTANGLEMENTS:
                for reupload in (False, True):
                    angles = rng.uniform(-math.pi, math.pi, size=(draws, n))
                    weights = rng.uniform(0, 2 * math.pi, size=(depth, n, 3))
                    state = circuits.final_state(
                        torch.from_numpy(angles),
                        torch.from_numpy(weights),
                        reupload=reupload,
                        entanglement=entanglement,
                    )
                    ours = circuits.z_expectations(state).numpy()
                    norm = (state.real**2 + state.imag**2).sum(dim=1)
                    norm_error = max(norm_error, float((norm - 1.0).abs().max()))
                    out_of_range = max(out_of_range, float(np.abs(ours).max()) - 1.0)
                    for row in range(draws):
                        theirs = pennylane_state_free(
                            angles[row], weights, reupload=reupload, entanglement=entanglement
                        )
                        worst = max(worst, float(np.abs(ours[row] - theirs).max()))
                        if entanglement == "ring" and not reupload:
                            template = pennylane_template(angles[row], weights)
                            worst_template = max(
                                worst_template, float(np.abs(ours[row] - template).max())
                            )
                    cases += draws
    return {
        "cases": cases,
        "max_abs_difference_gates": worst,
        "max_abs_difference_templates": worst_template,
        "max_abs_norm_error": norm_error,
        "max_expectation_beyond_one": max(out_of_range, 0.0),
    }


def _mixed(
    angles: torch.Tensor,
    weights: torch.Tensor,
    *,
    reupload: bool,
    entanglement: circuits.Entanglement,
    mix: torch.Tensor,
) -> torch.Tensor:
    """One number from the circuit's expectations."""
    out = circuits.circuit(angles, weights, reupload=reupload, entanglement=entanglement)
    return (out @ mix).sum()


def parameter_shift() -> dict[str, float]:
    rng = np.random.default_rng(1)
    worst = 0.0
    cases: tuple[tuple[int, int, circuits.Entanglement, bool], ...] = (
        (2, 1, "linear", False),
        (4, 2, "ring", False),
        (4, 2, "full", True),
        (6, 4, "ring", True),
    )
    for n, depth, entanglement, reupload in cases:
        angles = torch.from_numpy(rng.uniform(-1.5, 1.5, size=(3, n)))
        weights = torch.from_numpy(rng.uniform(0, 2 * math.pi, size=(depth, n, 3)))
        weights.requires_grad_(True)
        angles.requires_grad_(True)
        mix = torch.from_numpy(rng.normal(size=n))

        value = partial(_mixed, reupload=reupload, entanglement=entanglement, mix=mix)
        value(angles, weights).backward()  # type: ignore[no-untyped-call]
        assert weights.grad is not None  # noqa: S101
        with torch.no_grad():
            for index in np.ndindex(*weights.shape):
                shift = torch.zeros_like(weights)
                shift[index] = math.pi / 2
                rule = (value(angles, weights + shift) - value(angles, weights - shift)) / 2
                worst = max(worst, abs(float(rule) - float(weights.grad[index])))
    return {"max_abs_difference": worst}


def gradient_check(name: str, *, entries: int = 4, step: float = 1e-6) -> float:
    """Largest |autograd - central difference| / (1 + |autograd|) over sampled parameters."""
    torch.manual_seed(0)
    shape, x, s = _inputs(name, 5, 3)
    model = networks.build(name, shape, BASE).double().eval()
    y = torch.randn(5, generator=torch.Generator().manual_seed(4), dtype=torch.float64)
    model.loss(x, s, y, classification=False).backward()  # type: ignore[no-untyped-call]
    rng = np.random.default_rng(5)
    worst = 0.0
    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue
        flat = parameter.detach().view(-1)
        gradient = parameter.grad.view(-1) if parameter.grad is not None else torch.zeros_like(flat)
        for i in rng.choice(flat.numel(), size=min(entries, flat.numel()), replace=False):
            original = float(flat[i])
            with torch.no_grad():
                flat[i] = original + step
                up = float(model.loss(x, s, y, classification=False))
                flat[i] = original - step
                down = float(model.loss(x, s, y, classification=False))
                flat[i] = original
            numeric = (up - down) / (2 * step)
            auto = float(gradient[i])
            worst = max(worst, abs(auto - numeric) / (1 + abs(auto)))
    return worst


def memorise(name: str, *, steps: int = 600) -> dict[str, float]:
    """Mean squared error on 16 random targets before and after fitting them."""
    torch.manual_seed(0)
    shape, x, s = _inputs(name, 16, 7)
    model = networks.build(name, shape, BASE).double()
    y = torch.randn(16, generator=torch.Generator().manual_seed(8), dtype=torch.float64)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    with torch.no_grad():
        before = float(((model(x, s) - y) ** 2).mean())
    for _ in range(steps):
        optimizer.zero_grad()
        model.loss(x, s, y, classification=False).backward()  # type: ignore[no-untyped-call]
        optimizer.step()
    model.eval()
    with torch.no_grad():
        after = float(((model(x, s) - y) ** 2).mean())
    return {"before": before, "after": after}


CONTROLS = ("linear", "seasonal", "interaction", "regime", "noise")
NOISE_SHARE = 0.5


def control_problem(kind: str, *, series: int = 12, months: int = 420) -> problems.Problem:
    """Panels whose next value is a known function of the past plus noise. The best possible loss
    (squared error over training variance) is about `oracle`."""
    rng = np.random.default_rng(11 + CONTROLS.index(kind))
    parts = problems._Parts()
    values = {}
    for index in range(series):
        other = rng.normal(size=months)
        y = rng.normal(size=months)
        noise = rng.normal(size=months)
        for t in range(12, months - 1):
            if kind == "linear":
                y[t + 1] = 0.6 * y[t] - 0.3 * y[t - 1] + 0.7 * noise[t]
            elif kind == "seasonal":
                y[t + 1] = 0.8 * y[t - 11] + 0.6 * noise[t]
            elif kind == "interaction":
                y[t + 1] = 1.2 * y[t] * other[t] / (1 + abs(y[t] * other[t])) + 0.3 * other[t]
                y[t + 1] += 0.5 * noise[t]
            elif kind == "regime":
                y[t + 1] = (0.8 if y[t] > 0 else -0.8) * y[t] - 0.4 + 0.5 * noise[t]
            else:
                y[t + 1] = noise[t]
        start = np.datetime64("1980-01", "M")
        stamps = np.arange(start, start + np.timedelta64(months, "M"))
        problems._add(parts, index, stamps, np.column_stack([y, other]), y, seasonal=True)
        values[index] = (stamps, y)
    return problems._assemble(
        parts,
        name=f"control_{kind}",
        title=f"Positive control: {kind}",
        channel_names=("target", "other"),
        scaled_channels=(True, True),
        series_names=tuple(str(i) for i in range(series)),
        train_end="2003-12",
        validation_end="2008-12",
        calendar_static=False,
        values=values,
        target_channel=0,
    )


def oracle_loss(kind: str, problem: problems.Problem, data: problems.Scaled) -> float:
    """The loss of forecasting with the true function: the noise alone."""
    spread = {"linear": 0.7, "seasonal": 0.6, "interaction": 0.5, "regime": 0.5, "noise": 1.0}[kind]
    return float(np.mean((spread / data.scale[problem.validation]) ** 2))


CONTROL_PARAMS: dict[str, Any] = BASE | {"width": 32, "learning_rate": 5e-3, "lookback": 12}
MACHINE_PARAMS: dict[str, dict[str, Any]] = {
    "ridge": {"lookback": 12, "alpha": 1.0},
    "xgboost": {
        "lookback": 12,
        "learning_rate": 0.03,
        "max_depth": 4,
        "min_child_weight": 5.0,
        "subsample": 0.8,
        "colsample": 0.8,
        "l2": 1.0,
    },
}


def _control_job(job: tuple[str, str]) -> dict[str, Any]:
    kind, name = job
    torch.set_num_threads(1)
    problem = control_problem(kind)
    data = problems.scaled(problem)
    params = MACHINE_PARAMS.get(name, CONTROL_PARAMS)
    outcome = models.fit(problem, data, name, params, seed=0, max_epochs=80, patience=15)
    loss = measures.score(problem, data, problem.validation, outcome.predict(problem.validation))
    return {
        "control": kind,
        "model": name,
        "validation_loss": loss,
        "oracle_loss": oracle_loss(kind, problem, data),
    }


def controls(workers: int = 8) -> list[dict[str, Any]]:
    """One fixed setting per model: a control tells whether the code can find a signal, not how
    well a tuned model would."""
    jobs = [
        (kind, name)
        for kind in CONTROLS
        for name in ("ridge", "xgboost", *networks.DEEP, *networks.HYBRIDS)
    ]
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = "1"
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=context) as pool:
        return list(pool.map(_control_job, jobs))


def main() -> None:
    torch.set_num_threads(1)
    from prometheus.arena.v2 import study

    report: dict[str, Any] = {
        "circuit_against_pennylane": circuit_against_pennylane(),
        "parameter_shift": parameter_shift(),
    }
    print(report, flush=True)
    report["gradient_check"] = {name: gradient_check(name) for name in NETWORKS}
    print("gradient check", max(report["gradient_check"].values()), flush=True)
    report["memorise"] = {name: memorise(name) for name in NETWORKS}
    print("memorise", {k: round(v["after"], 4) for k, v in report["memorise"].items()}, flush=True)
    report["controls"] = controls()
    target: Path = study.OUTPUT / "results" / "verification.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print("written", target, flush=True)


if __name__ == "__main__":
    main()
