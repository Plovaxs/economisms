"""The second model arena: the checks of protocol section 7 in a form that runs in the test suite,
and the rules that keep the test period out of every choice."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from prometheus.arena.v2 import circuits, measures, networks, problems, sources, training

pytest.importorskip("optuna")
pytest.importorskip("statsmodels")

from prometheus.arena.v2 import econometric, models, study, verification  # noqa: E402


@pytest.fixture(autouse=True)
def one_thread() -> Iterator[None]:
    """These networks are tiny: many threads cost more than they compute."""
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.fixture(scope="module")
def control() -> problems.Problem:
    return verification.control_problem("linear", series=3, months=360)


def test_the_circuit_agrees_with_pennylane() -> None:
    pytest.importorskip("pennylane")
    rng = np.random.default_rng(0)
    for n, depth, entanglement, reupload in (
        (2, 1, "linear", False),
        (4, 2, "ring", False),
        (4, 2, "full", True),
        (6, 2, "ring", True),
    ):
        angles = rng.uniform(-3.0, 3.0, size=(2, n))
        weights = rng.uniform(0.0, 6.0, size=(depth, n, 3))
        state = circuits.final_state(
            torch.from_numpy(angles),
            torch.from_numpy(weights),
            reupload=reupload,
            entanglement=entanglement,  # type: ignore[arg-type]
        )
        ours = circuits.z_expectations(state).numpy()
        assert np.allclose((state.abs() ** 2).sum(dim=1).numpy(), 1.0, atol=1e-12)
        assert np.abs(ours).max() <= 1.0 + 1e-12
        for row in range(2):
            theirs = verification.pennylane_state_free(
                angles[row], weights, reupload=reupload, entanglement=entanglement
            )
            assert np.allclose(ours[row], theirs, atol=1e-10)


def test_the_circuit_gradient_obeys_the_parameter_shift_rule() -> None:
    assert verification.parameter_shift()["max_abs_difference"] < 1e-10


@pytest.mark.parametrize(
    "name", ["mlp", "gru", "tcn", "nhits", "deepar", "transformer", "ssm_selective", "hybrid_cnn"]
)
def test_gradients_match_finite_differences(name: str) -> None:
    assert verification.gradient_check(name, entries=2) < 1e-6


@pytest.mark.parametrize("name", ["gru", "patchtst", "hybrid_gru"])
def test_a_network_can_memorise_a_handful_of_targets(name: str) -> None:
    result = verification.memorise(name, steps=300)
    assert result["after"] < 0.05 < result["before"]


def test_stacks_of_dilations_are_deepened_until_they_see_the_window() -> None:
    assert networks.covering_depth(2, 3, 12, 1) == 3  # receptive field 7, then 15
    assert networks.covering_depth(2, 3, 12, 2) == 2  # two convolutions a block reach 13
    assert networks.covering_depth(1, 2, 36, 1) == 6
    torch.manual_seed(0)
    shape = networks.Shape(lookback=12, channels=1, static=0, target_channel=0)
    model = networks.build(
        "dilated_cnn", shape, {"width": 8, "depth": 2, "kernel": 3, "dropout": 0.0}
    )
    x = torch.randn(1, 12, 1, requires_grad=True)
    model(x, torch.zeros(1, 0)).sum().backward()
    assert x.grad is not None
    assert x.grad[0, 0, 0] != 0.0  # the oldest step of the window reaches the forecast


def test_a_transformer_encoding_is_normalised_so_a_hybrid_cannot_start_saturated() -> None:
    """The defect the seasonal control found: a pre-norm stack with no last norm, whose output
    grew until every angle sat at the end of the tanh."""
    torch.manual_seed(0)
    shape = networks.Shape(lookback=12, channels=2, static=0, target_channel=0)
    model = networks.build("hybrid_transformer", shape, verification.CONTROL_PARAMS)
    assert isinstance(model, networks.Hybrid)
    with torch.no_grad():
        model.encoder.body.norm.weight.fill_(1.0)  # type: ignore[union-attr, operator]
        loud = 100.0 * model.encoder(torch.randn(32, 12, 2))
        assert float((model.squeeze(loud).abs() > 0.99).float().mean()) < 0.2


def test_the_ablations_share_their_encoder_and_differ_only_after_it() -> None:
    shape = networks.Shape(lookback=12, channels=1, static=2, target_channel=0)
    built = {}
    for ablation in networks.ABLATIONS:
        torch.manual_seed(3)
        built[ablation] = networks.build("hybrid_gru", shape, verification.BASE, ablation=ablation)
    reference = built["trainable"].encoder.state_dict()  # type: ignore[union-attr]
    for model in built.values():
        state = model.encoder.state_dict()  # type: ignore[union-attr, operator]
        assert all(torch.equal(state[k], reference[k]) for k in reference)
    assert torch.equal(built["frozen"].weights, built["trainable"].weights)  # type: ignore[arg-type]
    assert not built["frozen"].weights.requires_grad  # type: ignore[union-attr]
    assert not hasattr(built["classical"], "weights")
    assert not hasattr(built["no_circuit"], "substitute")
    assert not hasattr(built["no_bottleneck"], "bottleneck")


@pytest.mark.parametrize(("size", "budget"), [(2, 6), (4, 12), (4, 24), (4, 48), (8, 96)])
def test_the_classical_control_is_about_as_large_as_the_circuit(size: int, budget: int) -> None:
    held = sum(p.numel() for p in networks._substitute(size, budget).parameters())
    assert abs(held - budget) <= max(size, budget // 4)


def test_development_has_no_test_sample_and_no_value_from_the_test_period(
    control: problems.Problem,
) -> None:
    seen = problems.development(control)
    first = control.target_month[control.test].min()
    assert len(seen.test) == 0
    assert seen.target_month.max() < first
    assert all(months.max() < first for months, _ in seen.values.values())
    assert len(seen.train) == len(control.train)
    assert np.array_equal(seen.target[seen.validation], control.target[control.validation])


def test_changing_the_test_period_changes_nothing_a_choice_can_read(
    control: problems.Problem,
) -> None:
    first = control.target_month[control.test].min()
    later = control.target_month >= first
    target = np.where(later, control.target + 100.0, control.target)
    windows = control.windows.copy()
    windows[control.decision_month >= first] += 100.0
    values = {
        k: (months, np.where(months >= first, series + 100.0, series))
        for k, (months, series) in control.values.items()
    }
    changed = replace(control, target=target, windows=windows, values=values)
    before, after = problems.development(control), problems.development(changed)
    assert np.array_equal(before.windows, after.windows)
    assert np.array_equal(before.target, after.target)
    for k in before.values:
        assert np.array_equal(before.values[k][1], after.values[k][1])
    assert np.array_equal(problems.scaled(before).x, problems.scaled(after).x)
    assert np.array_equal(problems.scaled(control).scale, problems.scaled(changed).scale)


@pytest.mark.parametrize(
    ("name", "config"),
    [
        ("ar", {"p": 3}),
        ("arima", {"order": [1, 1, 1]}),
        ("ets", {"trend": True, "damped": True, "seasonal": None}),
    ],
)
def test_an_econometric_forecast_reads_nothing_after_its_decision_month(
    control: problems.Problem, name: str, config: dict[str, object]
) -> None:
    rows = control.test[control.series[control.test] == 0]
    cut = control.decision_month[rows][10]
    months, series = control.values[0]
    altered = np.where(months > cut, series + 50.0, series)
    changed = replace(
        control,
        values=dict(control.values) | {0: (months, altered)},
        target=np.where(
            (control.series == 0) & (control.target_month > cut),
            control.target + 50.0,
            control.target,
        ),
    )
    data = problems.scaled(control)
    before = econometric.forecast(control, data, name, config, 0, rows[:11])
    after = econometric.forecast(changed, data, name, config, 0, rows[:11])
    assert np.allclose(before, after)


def test_scaling_uses_the_training_part_and_puts_past_targets_in_target_units(
    control: problems.Problem,
) -> None:
    data = problems.scaled(control)
    for s in range(len(control.series_names)):
        own = control.train[control.series[control.train] == s]
        assert data.scale[own][0] == pytest.approx(control.target[own].std())
    rows = control.train[:5]
    last = data.x[rows, -1, 0]
    expected = (control.windows[rows, -1, 0] - data.center[rows]) / data.scale[rows]
    assert np.allclose(last, expected, atol=1e-6)


def test_the_loss_counts_a_month_once_however_many_series_it_holds(
    control: problems.Problem,
) -> None:
    data = problems.scaled(control)
    rows = control.validation
    months, loss = measures.monthly(
        control, rows, measures.losses(control, data, rows, np.zeros(len(rows)))
    )
    assert len(months) == len(np.unique(control.target_month[rows]))
    assert measures.score(control, data, rows, np.zeros(len(rows))) == pytest.approx(loss.mean())


def test_test_samples_are_not_predicted_before_a_selection_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(study, "CHAMPIONS", tmp_path / "champions.json")
    with pytest.raises(ValueError, match="not named"):
        study.evaluate("n1_inflation", "mlp", work=tmp_path)
    with pytest.raises(ValueError, match="test stays unread"):
        study.read_selection("n1_inflation", "mlp", tmp_path)


def test_training_stops_early_and_keeps_the_best_epoch(control: problems.Problem) -> None:
    data = problems.scaled(control)
    train = training.take(control, data, control.train, 12)
    validation = training.take(control, data, control.validation, 12)
    shape = networks.Shape(12, 2, 0, 0)
    run = training.fit(
        lambda: networks.build("mlp", shape, verification.CONTROL_PARAMS),
        train,
        validation,
        training.Settings(max_epochs=30, patience=3),
        classification=False,
        seed=0,
    )
    scores = [h["validation_loss"] for h in run.history]
    assert run.validation_loss == min(scores) == scores[run.best_epoch - 1]
    assert run.stop == "patience"
    assert run.epochs == run.best_epoch + 3
    again = training.predict(run.model, validation, classification=False)
    assert training.loss_of(again, validation) == pytest.approx(run.validation_loss)


def test_a_stopped_search_resumes_to_the_same_choice(
    control: problems.Problem, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Past the random draws the sampler reads the recorded losses, so both parts are covered."""
    monkeypatch.setattr(study.problems, "build", lambda name: control)

    def run(part: str) -> dict[str, Any]:
        return study.search(
            "control",
            "ridge",
            trials=20,
            directory=tmp_path / part,
            checkpoints=tmp_path / "journal",
        )

    whole = run("whole")
    journal = tmp_path / "journal" / "control__ridge.jsonl"
    lines = journal.read_text(encoding="utf-8").splitlines()
    # the stamp, 17 finished trials, and a line the stop cut short
    journal.write_text("\n".join(lines[:18]) + "\n" + lines[18][:20], encoding="utf-8")
    resumed = run("resumed")
    assert resumed["replayed_trials"] == 17
    assert [t["params"] for t in resumed["trials"]] == [t["params"] for t in whole["trials"]]
    assert resumed["B"] == whole["B"]
    assert resumed["validation_loss"] == whole["validation_loss"]


def test_a_journal_made_under_other_limits_is_not_used(tmp_path: Path) -> None:
    path = tmp_path / "x.jsonl"
    first = study.Journal(path, {"max_epochs": 150})
    first.add({"number": 0, "params": {"a": 1}, "seconds": 1.0, "validation_loss": 0.5})
    assert study.Journal(path, {"max_epochs": 150}).recall(0, {"a": 1}) is not None
    assert study.Journal(path, {"max_epochs": 150}).recall(0, {"a": 2}) is None
    assert study.Journal(path, {"max_epochs": 60}).known == []


def test_every_searched_model_has_a_family_and_a_space() -> None:
    optuna = pytest.importorskip("optuna")
    problem = verification.control_problem("linear", series=2, months=300)
    names = models.searched_models(problem)
    assert len(names) == len(set(names))
    for name in names:
        assert models.family(name) != "basic"
        draw = optuna.create_study().ask()
        params = models.space(draw, problem, name)
        assert params["lookback"] in problem.lookbacks


def test_the_panels_are_what_the_manifest_says() -> None:
    if not (sources.DATA_DIR / sources.MANIFEST).is_file():
        pytest.skip("the panels are not in this checkout")
    panel = problems.build("n1_inflation")
    assert len(panel.series_names) == len(sources.COUNTRIES)
    assert str(panel.target_month[panel.train].max()) == "2004-12"
    assert str(panel.target_month[panel.test].min()) == "2012-01"
    assert str(panel.target_month[panel.test].max()) == "2026-09"
