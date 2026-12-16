"""The model arena: no look-ahead, one decision rule, and a recorded run that matches its report."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from prometheus.arena.compare import BETTER, SAME, WORSE, evaluate_task, paired_verdict
from prometheus.arena.fit import fit_model, prepare
from prometheus.arena.models import MODELS
from prometheus.arena.tasks import DATA_DIR, TASK_BUILDERS, Task, split_indices
from prometheus.evidence.contracts import verified_payload
from prometheus.evidence.export import export_evidence_bundle
from prometheus.orchestration.model_arena_run import (
    ModelArenaRunConfig,
    run_model_arena,
    summarise,
)
from prometheus.orchestration.recipes import (
    ResourceLimits,
    default_recipe,
    prepare_recipe,
)

ROOT = Path(__file__).resolve().parents[2]
RECORDED = ROOT / "docs" / "arena" / "results.json"
BY_KEY = {spec.key: spec for spec in MODELS}


def _months(n: int) -> tuple[date, ...]:
    return tuple(date(1900 + i // 12, i % 12 + 1, 1) for i in range(n))


def _synthetic(n: int = 260, *, seed: int = 0) -> Task:
    """next value = 0.8 x the latest input + a little noise: a linear model should find it."""
    rng = np.random.default_rng(seed)
    inputs = rng.normal(size=(n, 3, 2))
    targets = 0.8 * inputs[:, -1, 0] + 0.2 * rng.normal(size=n)
    months = _months(n + 1)
    return Task(
        name="synthetic",
        title="Synthetic",
        question="?",
        kind="regression",
        loss_name="mean squared error",
        naive_name="zero",
        decision_months=months[:-1],
        target_months=months[1:],
        inputs=inputs,
        targets=targets,
        naive=np.zeros(n),
        validation_start=months[int(n * 0.6)],
        test_start=months[int(n * 0.8)],
    )


# --------------------------------------------------------------------------- the four tasks


@pytest.fixture(scope="module", params=sorted(TASK_BUILDERS))
def task(request: pytest.FixtureRequest) -> Task:
    return TASK_BUILDERS[request.param](DATA_DIR)


def test_the_target_always_lies_after_the_decision_month(task: Task) -> None:
    ahead = 6 if task.name == "recession" else 1
    for decided, target in zip(task.decision_months, task.target_months, strict=True):
        assert (target.year - decided.year) * 12 + target.month - decided.month >= ahead
    assert list(task.decision_months) == sorted(task.decision_months)


def test_the_split_is_chronological_and_purged(task: Task) -> None:
    split = split_indices(task)
    assert max(task.target_months[i] for i in split.train) < task.validation_start
    assert min(task.decision_months[i] for i in split.validation) >= task.validation_start
    assert max(task.target_months[i] for i in split.validation) < task.test_start
    assert min(task.decision_months[i] for i in split.test) >= task.test_start


def test_inputs_hold_no_value_from_the_target_month(task: Task) -> None:
    """For one-month-ahead tasks the latest input is last month's target series, never this one."""
    if task.name == "recession":
        pytest.skip("the recession target is a label, not one of the input series")
    latest = task.inputs[:, -1, 0]
    assert np.allclose(latest[1:], task.targets[:-1])
    assert not np.allclose(latest, task.targets)
    if task.name == "volatility":
        assert np.allclose(task.naive, latest)
    if task.name == "inflation":
        assert np.allclose(task.naive, task.inputs[:, :, 0].mean(axis=1))


def test_standardisation_and_components_come_from_training_samples_only() -> None:
    original = _synthetic()
    split = split_indices(original)
    inputs, targets = original.inputs.copy(), original.targets.copy()
    later = np.concatenate([split.validation, split.test])
    inputs[later] = inputs[later] * 50.0 + 1000.0
    targets[split.test] += 1000.0
    changed = replace(original, inputs=inputs, targets=targets)
    before, after = prepare(original, split), prepare(changed, split)
    for view in ("flat", "sequence", "compressed"):
        assert np.array_equal(before.views[view]["train"], after.views[view]["train"])
    assert (before.target_mean, before.target_scale) == (after.target_mean, after.target_scale)


@pytest.mark.parametrize("key", ["linear", "rbf_kernel", "quantum_kernel", "mlp", "vqc"])
def test_test_targets_never_reach_a_fitted_model(key: str) -> None:
    original = _synthetic()
    split = split_indices(original)
    targets = original.targets.copy()
    targets[split.test] = -targets[split.test] + 9.0
    changed = replace(original, targets=targets)
    fits = [
        fit_model(BY_KEY[key], prepare(t, split), seed=1, max_epochs=15, patience=5)
        for t in (original, changed)
    ]
    assert np.array_equal(fits[0].test, fits[1].test)
    assert fits[0].setting == fits[1].setting


# --------------------------------------------------------------------------- the decision rule


def test_the_verdict_needs_the_whole_interval_on_one_side() -> None:
    rng = np.random.default_rng(0)
    other = rng.normal(1.0, 0.1, size=240)
    kwargs = {"confidence": 0.99, "resamples": 500, "seed": 0}
    assert paired_verdict(other - 0.5, other, **kwargs)["verdict"] == BETTER
    assert paired_verdict(other + 0.5, other, **kwargs)["verdict"] == WORSE
    noisy = other + rng.normal(0.0, 1.0, size=240)
    assert paired_verdict(noisy, other, **kwargs)["verdict"] == SAME
    assert paired_verdict(other, other, **kwargs)["verdict"] == SAME


def test_the_reference_and_family_models_are_chosen_on_validation_not_test() -> None:
    models = [
        BY_KEY[k] for k in ("naive", "linear", "rbf_kernel", "quantum_kernel", "rbf_compressed")
    ]
    original = _synthetic()
    kwargs = {
        "seed": 0,
        "n_seeds": 1,
        "max_epochs": 2,
        "patience": 2,
        "resamples": 200,
        "models": models,
    }
    first = evaluate_task(original, **kwargs)
    split = split_indices(original)
    targets = original.targets.copy()
    # now the naive zero forecast is (almost) perfect on the test period
    targets[split.test] = 0.001 * np.cos(np.arange(len(split.test)))
    second = evaluate_task(replace(original, targets=targets), **kwargs)
    assert first["reference_model"] == second["reference_model"] != "naive"
    assert first["family_best"] == second["family_best"]
    assert second["models"][second["reference_model"]]["verdict"] == "reference"
    assert second["models"]["naive"]["verdict"] == BETTER


def test_a_model_that_learns_the_signal_is_better_than_the_naive_rule() -> None:
    models = [BY_KEY[k] for k in ("naive", "linear", "quantum_kernel", "rbf_compressed")]
    report = evaluate_task(
        _synthetic(), seed=0, n_seeds=1, max_epochs=2, patience=2, resamples=200, models=models
    )
    assert report["reference_model"] == "linear"
    assert report["models"]["linear"]["skill_vs_naive"] > 0.7
    assert report["models"]["naive"]["verdict"] == WORSE
    assert report["models"]["rbf_compressed"]["verdict"] == "control"
    assert "rbf_compressed" not in report["family_best"].values()
    assert [q["model"] for q in report["quantum_part"]] == ["quantum_kernel"]


def test_every_quantum_containing_model_has_a_control() -> None:
    quantum = {spec.key for spec in MODELS if spec.family in ("quantum", "hybrid")}
    controls = {spec.control_of for spec in MODELS if spec.control_of}
    assert quantum == controls
    for spec in MODELS:
        if spec.control_of:
            twin = BY_KEY[spec.control_of]
            assert spec.view == twin.view, f"{spec.key} must read what {twin.key} reads"


def test_a_trained_control_is_about_the_size_of_its_quantum_model() -> None:
    task = _synthetic()
    data = prepare(task, split_indices(task))
    sizes = {
        key: fit_model(BY_KEY[key], data, seed=0, max_epochs=1, patience=1).n_parameters
        for key in ("vqc", "small_net", "hybrid_mlp", "twin_mlp", "hybrid_gru", "twin_gru")
    }
    for model, control in (
        ("vqc", "small_net"),
        ("hybrid_mlp", "twin_mlp"),
        ("hybrid_gru", "twin_gru"),
    ):
        assert abs(sizes[model] - sizes[control]) <= 0.1 * sizes[model], sizes


# --------------------------------------------------------------------------- the job


def test_the_job_is_registered_and_its_default_recipe_is_admitted() -> None:
    config = default_recipe("model_arena")
    assert config["tasks"] == ["recession", "inflation", "volatility", "market_return"]
    prepared = prepare_recipe("model_arena", config, limits=ResourceLimits())
    assert prepared.estimate.training_work == 300 * 27 * 4 * 3


@pytest.mark.parametrize(
    "change",
    [
        {"tasks": ()},
        {"tasks": ("recession", "recession")},
        {"tasks": ("horoscope",)},
        {"n_seeds": 0},
        {"n_seeds": 11},
        {"max_epochs": 0},
        {"patience": 0},
        {"bootstrap_resamples": 10},
        {"seed": -1},
    ],
)
def test_bad_configurations_are_refused(change: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        ModelArenaRunConfig(**change)  # type: ignore[arg-type]


def test_a_small_run_produces_a_verifiable_artifact(tmp_path: Path) -> None:
    config = ModelArenaRunConfig(
        tasks=("volatility",), n_seeds=1, max_epochs=2, patience=2, bootstrap_resamples=100
    )
    result = run_model_arena(config)
    path = tmp_path / "arena.json"
    export_evidence_bundle(result.evidence_bundle, path)
    kind, payload, _ = verified_payload(json.loads(path.read_text()), require_integrity=True)
    assert kind == "model_arena"
    table = payload["tasks"]["volatility"]["models"]
    assert set(table) == {spec.key for spec in MODELS}
    assert set(payload["skill_vs_naive_by_family"]) == {
        "Classical",
        "Deep learning",
        "Quantum",
        "Hybrid quantum-classical",
    }
    assert payload["limitations"]


def test_the_recorded_run_agrees_with_its_own_headline_and_uses_the_protocol_budget() -> None:
    recorded = json.loads(RECORDED.read_text(encoding="utf-8"))
    assert recorded["config"] == default_recipe("model_arena")
    for key, value in summarise(recorded["tasks"]).items():
        assert recorded[key] == value, key
    for task in recorded["tasks"].values():
        assert set(task["models"]) == {spec.key for spec in MODELS}
