"""The audit of the first arena: it runs end to end on one small task and writes what it finds.

The first arena's own code and recorded results are read, never changed; the audit's output goes to
a temporary folder here."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

pytest.importorskip("optuna")
pytest.importorskip("statsmodels")
pytest.importorskip("pennylane")

from prometheus.arena import fit as v1_fit  # noqa: E402
from prometheus.arena import models as v1_models  # noqa: E402
from prometheus.arena import tasks as v1_tasks  # noqa: E402
from prometheus.arena.v2 import audit_v1, study  # noqa: E402

KEPT = ("linear", "rbf_kernel", "mlp", "gru", "hybrid_mlp", "rbf_compressed")
"""One of each kind of model: a network on a flat and on a sequence view, a hybrid, and the two
reference fits. The audit itself runs the whole list; the test runs it on a short one."""


@pytest.fixture(autouse=True)
def short_and_quiet(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    monkeypatch.setattr(audit_v1, "MAX_EPOCHS", 3)
    monkeypatch.setattr(v1_fit, "LEARNING_RATES", (0.01,))
    monkeypatch.setattr(v1_models, "MODELS", tuple(m for m in v1_models.MODELS if m.key in KEPT))
    yield
    torch.set_num_threads(before)


def _only(monkeypatch: pytest.MonkeyPatch, task: str) -> None:
    monkeypatch.setattr(v1_tasks, "TASK_BUILDERS", {task: v1_tasks.TASK_BUILDERS[task]})


def test_the_audit_trains_every_network_full_batch_and_in_mini_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _only(monkeypatch, "recession")
    result = audit_v1.audit()
    runs = result["recession"]
    assert runs and all(set(r) == {"full_batch", "mini_batch"} for r in runs.values())
    one = next(iter(runs.values()))["full_batch"]
    assert one["best_step"] >= 1 and one["untrained_validation_loss"] > 0.0
    assert len(one["validation_curve"]) >= 1


def test_the_gradients_and_the_memorisation_of_every_network_are_checked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _only(monkeypatch, "inflation")
    result = audit_v1.networks_audit()["inflation"]
    assert result
    for row in result.values():
        assert row["gradient_error"] < 1e-5 and row["parameters"] > 0
        assert row["memorise_after"] <= row["memorise_before"]


def test_the_linear_and_kernel_models_are_compared_with_scikit_learn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A regression task here; the classification task goes through `main` below."""
    _only(monkeypatch, "inflation")
    result = audit_v1.references_audit()
    task = result["inflation"]
    assert task and all(r["max_abs_difference"] < 1e-2 for r in task.values())
    assert result["quantum_kernel_against_pennylane"] < 1e-4


def test_the_audit_writes_both_of_its_result_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _only(monkeypatch, "recession")
    monkeypatch.setattr(study, "OUTPUT", tmp_path)
    audit_v1.main()
    assert (tmp_path / "results" / "v1_implementation_audit.json").is_file()
    assert (tmp_path / "results" / "v1_training_audit.json").is_file()
    assert "untrained" in capsys.readouterr().out
