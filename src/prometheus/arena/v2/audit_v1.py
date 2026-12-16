"""An audit of the first arena's implementations, on training and validation samples only.

- **Training.** The first arena updates its weights once an epoch, on the whole training set. For
  each neural model and task (seed 0): the loss of the untrained network, the step it kept and its
  loss there, and the same architecture trained in mini-batches instead.
- **Gradients.** Each network against central differences, in double precision.
- **Wiring.** Each network fits sixteen training inputs with targets it has to memorise.
- **References.** Its ridge, logistic and kernel models against scikit-learn, and its quantum
  feature map against PennyLane.

No test sample is scored, and the first arena's code and recorded results are untouched.
`python -m prometheus.arena.v2.audit_v1` writes `results/v1_training_audit.json` and
`results/v1_implementation_audit.json`.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import torch
from torch import nn

from prometheus.arena import fit as v1_fit
from prometheus.arena import models as v1_models
from prometheus.arena import tasks as v1_tasks
from prometheus.arena.v2 import study
from prometheus.quantum import statevector

MAX_EPOCHS, PATIENCE, BATCH = 300, 30, 64


def _train(
    spec: v1_models.ModelSpec,
    data: v1_fit.Prepared,
    *,
    learning_rate: float,
    batch: int | None,
) -> dict[str, Any]:
    """One training run; `batch=None` is the first arena's one update an epoch."""
    assert spec.build is not None  # noqa: S101
    x_train = torch.tensor(data.views[spec.view]["train"], dtype=torch.float32)
    x_validation = torch.tensor(data.views[spec.view]["validation"], dtype=torch.float32)
    y = torch.tensor(
        (data.targets["train"] - data.target_mean) / data.target_scale, dtype=torch.float32
    )
    classification = data.kind == "classification"
    loss_function: nn.Module = nn.BCEWithLogitsLoss() if classification else nn.MSELoss()

    def validation_loss(model: nn.Module) -> float:
        with torch.no_grad():
            raw = model(x_validation).double()
        prediction = (
            torch.sigmoid(raw).numpy()
            if classification
            else raw.numpy() * data.target_scale + data.target_mean
        )
        return float(np.mean((prediction - data.targets["validation"]) ** 2))

    torch.manual_seed(0)
    model = spec.build(x_train.shape[-1])
    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=v1_fit.WEIGHT_DECAY
    )
    order = torch.Generator().manual_seed(0)
    untrained = validation_loss(model)
    best, best_step, stale, steps = math.inf, 0, 0, 0
    curve: list[float] = []
    for _ in range(MAX_EPOCHS):
        size = len(y) if batch is None else batch
        rows = torch.arange(len(y)) if batch is None else torch.randperm(len(y), generator=order)
        for part in torch.split(rows, size):
            optimizer.zero_grad()
            loss_function(model(x_train[part]), y[part]).backward()
            optimizer.step()
            steps += 1
        score = validation_loss(model)
        curve.append(score)
        if score < best:
            best, best_step, stale = score, steps, 0
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    return {
        "learning_rate": learning_rate,
        "untrained_validation_loss": untrained,
        "validation_loss": best,
        "best_step": best_step,
        "steps_run": steps,
        "validation_curve": [round(v, 6) for v in curve],
    }


def _gradient_error(
    model: nn.Module, x: torch.Tensor, y: torch.Tensor, loss: nn.Module, entries: int = 6
) -> float:
    """Largest |autograd - central difference| / (1 + |autograd|) over sampled parameters."""
    model.zero_grad()
    loss(model(x), y).backward()
    rng = np.random.default_rng(0)
    worst, step = 0.0, 1e-6
    for parameter in model.parameters():
        assert parameter.grad is not None  # noqa: S101
        flat, gradient = parameter.detach().view(-1), parameter.grad.view(-1)
        for i in rng.choice(flat.numel(), size=min(entries, flat.numel()), replace=False):
            original = float(flat[i])
            with torch.no_grad():
                flat[i] = original + step
                up = float(loss(model(x), y))
                flat[i] = original - step
                down = float(loss(model(x), y))
                flat[i] = original
            auto = float(gradient[i])
            worst = max(worst, abs(auto - (up - down) / (2 * step)) / (1 + abs(auto)))
    return worst


@contextmanager
def _double_precision() -> Iterator[None]:
    """The first arena's simulator works in single precision; finite differences need double.
    Its two precision-fixing helpers are replaced for the duration of the check only."""
    zero_state, signs = statevector.zero_state, statevector._z_signs

    def zero_double(batch: int, n_qubits: int) -> torch.Tensor:
        state = torch.zeros(batch, 1 << n_qubits, dtype=torch.complex128)
        state[:, 0] = 1.0
        return state

    statevector.zero_state = zero_double
    statevector._z_signs = lambda n: signs(n).double()  # type: ignore[assignment]
    try:
        yield
    finally:
        statevector.zero_state, statevector._z_signs = zero_state, signs


def networks_audit() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, build in v1_tasks.TASK_BUILDERS.items():
        task = build(v1_tasks.DATA_DIR)
        data = v1_fit.prepare(task, v1_tasks.split_indices(task))
        classification = data.kind == "classification"
        loss: nn.Module = nn.BCEWithLogitsLoss() if classification else nn.MSELoss()
        targets = (data.targets["train"][:16] - data.target_mean) / data.target_scale
        if classification:  # sixteen consecutive months can all be one class
            targets = np.random.default_rng(1).integers(0, 2, 16).astype(float)
        y = torch.tensor(targets, dtype=torch.float64)
        out[name] = {}
        for spec in v1_models.MODELS:
            if spec.fitter != "neural":
                continue
            assert spec.build is not None  # noqa: S101
            x = torch.tensor(data.views[spec.view]["train"][:16], dtype=torch.float64)
            with _double_precision():
                torch.manual_seed(0)
                model = spec.build(x.shape[-1]).double()
                error = _gradient_error(model, x[:8], y[:8], loss)
            torch.manual_seed(0)
            model = spec.build(x.shape[-1])
            inputs, wanted = x.float(), y.float()
            optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
            before = float(loss(model(inputs), wanted).detach())
            for _ in range(800):
                optimizer.zero_grad()
                loss(model(inputs), wanted).backward()
                optimizer.step()
            out[name][spec.key] = {
                "gradient_error": error,
                "parameters": sum(p.numel() for p in model.parameters()),
                "memorise_before": before,
                "memorise_after": float(loss(model(inputs), wanted).detach()),
            }
    return out


def references_audit() -> dict[str, Any]:
    """The first arena's ridge, logistic and kernel fits against another implementation."""
    import pennylane as qml
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.linear_model import LogisticRegression, Ridge

    out: dict[str, Any] = {}
    for name, build in v1_tasks.TASK_BUILDERS.items():
        task = build(v1_tasks.DATA_DIR)
        data = v1_fit.prepare(task, v1_tasks.split_indices(task))
        y = data.targets["train"]
        classification = data.kind == "classification"
        out[name] = {}
        for spec in v1_models.MODELS:
            if spec.fitter not in ("linear", "rbf_kernel"):
                continue
            fitted = v1_fit.fit_model(spec, data, seed=0, max_epochs=1, patience=1)
            x = data.views[spec.view]
            words = fitted.setting.replace(",", "").split()
            penalty = float(words[-1])
            if spec.fitter == "linear" and classification:
                model = LogisticRegression(C=1 / penalty, max_iter=100_000, tol=1e-12)
                other = model.fit(x["train"], y.astype(int)).predict_proba(x["validation"])[:, 1]
            elif spec.fitter == "linear":
                other = Ridge(alpha=penalty).fit(x["train"], y).predict(x["validation"])
            else:
                gamma = float(words[1]) / x["train"].shape[1]
                kernel = KernelRidge(alpha=penalty, kernel="rbf", gamma=gamma)
                other = kernel.fit(x["train"], y - y.mean()).predict(x["validation"]) + y.mean()
                if classification:
                    other = np.clip(other, 0.0, 1.0)
            out[name][spec.key] = {
                "setting": fitted.setting,
                "max_abs_difference": float(np.abs(other - fitted.validation).max()),
            }

    points = np.random.default_rng(0).uniform(-2.0, 2.0, size=(6, 4))
    device = qml.device("default.qubit", wires=4)

    @qml.qnode(device)  # type: ignore[untyped-decorator]
    def state(angles: np.ndarray) -> Any:
        for _ in range(2):
            for wire in range(4):
                qml.RY(angles[wire], wires=wire)
            for wire in range(4):
                qml.CNOT(wires=[wire, (wire + 1) % 4])
        return qml.state()

    states = np.array([state(p) for p in points])
    theirs = np.abs(states.conj() @ states.T) ** 2
    out["quantum_kernel_against_pennylane"] = float(
        np.abs(v1_fit._quantum(points, points, 1.0) - theirs).max()
    )
    return out


def audit() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, build in v1_tasks.TASK_BUILDERS.items():
        task = build(v1_tasks.DATA_DIR)
        data = v1_fit.prepare(task, v1_tasks.split_indices(task))
        out[name] = {}
        for spec in v1_models.MODELS:
            if spec.fitter != "neural":
                continue
            runs = {}
            for label, batch in (("full_batch", None), ("mini_batch", BATCH)):
                every = [
                    _train(spec, data, learning_rate=rate, batch=batch)
                    for rate in v1_fit.LEARNING_RATES
                ]
                runs[label] = min(every, key=lambda r: r["validation_loss"])
            out[name][spec.key] = runs
    return out


def main() -> None:
    torch.set_num_threads(1)
    checks = study.OUTPUT / "results" / "v1_implementation_audit.json"
    study._write(checks, {"networks": networks_audit(), "references": references_audit()})
    target = study.OUTPUT / "results" / "v1_training_audit.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    result = audit()
    target.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    for task, rows in result.items():
        print(task)
        for key, runs in rows.items():
            full, mini = runs["full_batch"], runs["mini_batch"]
            print(
                f"  {key:11s} untrained {full['untrained_validation_loss']:10.4f}"
                f"  full-batch {full['validation_loss']:10.4f} at step {full['best_step']:3d}"
                f"  mini-batch {mini['validation_loss']:10.4f} at step {mini['best_step']:4d}"
            )


if __name__ == "__main__":
    main()
