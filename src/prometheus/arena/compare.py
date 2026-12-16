"""Run every model on a task and decide, by one rule, which differences are real.

The reference is the classical model with the lowest **validation** loss (never chosen on the test
period). Each competing model's test loss is compared with the reference's, sample by sample, with a
moving-block bootstrap (blocks of 12 months, because monthly errors are serially dependent) and a
Bonferroni correction for the number of comparisons in the task. "Better" or "worse" needs the whole
interval on one side of zero; everything else is "no detectable difference".
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from prometheus.arena.fit import Fit, fit_model, prepare
from prometheus.arena.models import MODELS, ModelSpec
from prometheus.arena.tasks import Task, split_indices
from prometheus.experiments.block_bootstrap import moving_block_bootstrap
from prometheus.recessionnet.evaluation import roc_auc

BLOCK_MONTHS = 12
FAMILY_WISE_ERROR = 0.05

BETTER = "better"
WORSE = "worse"
SAME = "no detectable difference"


def paired_verdict(
    loss_model: np.ndarray,
    loss_other: np.ndarray,
    *,
    confidence: float,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Mean of (model loss - other loss): negative means the model is the more accurate."""
    difference = loss_model - loss_other
    interval = moving_block_bootstrap(
        lambda values: float(np.mean(values)),
        difference,
        min(BLOCK_MONTHS, len(difference)),
        np.random.default_rng(seed),
        n_resamples=resamples,
        confidence=confidence,
    )
    if interval.ci_high < 0.0:
        verdict = BETTER
    elif interval.ci_low > 0.0:
        verdict = WORSE
    else:
        verdict = SAME
    return {
        "difference": interval.point_estimate,
        "ci_low": interval.ci_low,
        "ci_high": interval.ci_high,
        "verdict": verdict,
    }


def _squared(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    values: np.ndarray = (prediction - target) ** 2
    return values


def evaluate_task(
    task: Task,
    *,
    seed: int,
    n_seeds: int,
    max_epochs: int,
    patience: int,
    resamples: int,
    models: Sequence[ModelSpec] = MODELS,
) -> dict[str, Any]:
    split = split_indices(task)
    data = prepare(task, split)
    test_target = data.targets["test"]
    fits: dict[str, list[Fit]] = {}
    for spec in models:
        repeats = n_seeds if spec.fitter == "neural" else 1
        fits[spec.key] = [
            fit_model(spec, data, seed=seed + k, max_epochs=max_epochs, patience=patience)
            for k in range(repeats)
        ]

    # Loss per test sample, averaged over seeds: what one randomly seeded training run costs.
    losses = {
        key: np.mean([_squared(run.test, test_target) for run in runs], axis=0)
        for key, runs in fits.items()
    }
    validation = {
        key: float(
            np.mean([_squared(run.validation, data.targets["validation"]).mean() for run in runs])
        )
        for key, runs in fits.items()
    }
    naive_loss = float(_squared(data.naive["test"], test_target).mean())

    competing = [spec for spec in models if spec.control_of is None]
    classical = [spec for spec in competing if spec.family == "classical"]
    if not classical:
        raise ValueError("the arena needs at least one classical model")
    reference = min(classical, key=lambda spec: validation[spec.key]).key
    confidence = 1.0 - FAMILY_WISE_ERROR / max(1, len(competing) - 1)

    table: dict[str, dict[str, Any]] = {}
    for spec in models:
        runs = fits[spec.key]
        seed_losses = [float(_squared(run.test, test_target).mean()) for run in runs]
        loss = float(losses[spec.key].mean())
        row: dict[str, Any] = {
            "label": spec.label,
            "family": spec.family,
            "role": "competitor" if spec.control_of is None else "control",
            "test_loss": loss,
            "skill_vs_naive": 1.0 - loss / naive_loss,
            "lowest_seed_loss": min(seed_losses),
            "highest_seed_loss": max(seed_losses),
            "validation_loss": validation[spec.key],
            "n_parameters": runs[0].n_parameters,
            "fit_seconds": sum(run.seconds for run in runs) / len(runs),
            "setting": runs[0].setting,
        }
        if task.kind == "classification":
            row["roc_auc"] = float(np.mean([roc_auc(run.test, test_target) for run in runs]))
        if spec.control_of is None and spec.key != reference:
            row.update(
                paired_verdict(
                    losses[spec.key],
                    losses[reference],
                    confidence=confidence,
                    resamples=resamples,
                    seed=seed,
                )
            )
        else:
            row["verdict"] = "reference" if spec.key == reference else "control"
        table[spec.key] = row

    family_best = {
        family: min(
            (spec for spec in competing if spec.family == family),
            key=lambda spec: validation[spec.key],
        ).key
        for family in dict.fromkeys(spec.family for spec in competing)
    }

    controls = [(spec, spec.control_of) for spec in models if spec.control_of in fits]
    quantum_part = []
    for spec, quantum_key in controls:
        outcome = paired_verdict(
            losses[quantum_key],
            losses[spec.key],
            confidence=1.0 - FAMILY_WISE_ERROR / len(controls),
            resamples=resamples,
            seed=seed,
        )
        outcome["verdict"] = {
            BETTER: "the quantum part helps",
            WORSE: "the quantum part hurts",
            SAME: SAME,
        }[outcome["verdict"]]
        quantum_part.append({"model": quantum_key, "control": spec.key, **outcome})

    test_months = [task.target_months[i] for i in split.test]
    return {
        "title": task.title,
        "question": task.question,
        "kind": task.kind,
        "loss_name": task.loss_name,
        "naive_name": task.naive_name,
        "n_train": int(len(split.train)),
        "n_validation": int(len(split.validation)),
        "n_test": int(len(split.test)),
        "test_from": min(test_months).isoformat(),
        "test_to": max(test_months).isoformat(),
        "reference_model": reference,
        "naive_test_loss": naive_loss,
        "confidence_level": confidence,
        "family_best": family_best,
        "models": table,
        "quantum_part": quantum_part,
    }
