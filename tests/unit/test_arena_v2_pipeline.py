"""The second arena from the first search to the written documents, run on small synthetic problems.

The seven problems of the study are replaced by seven small controls (a classification among them)
and a short list of models, so that every stage runs in a minute or two: the search, the naming of
the compared models, the evaluation, the report, the figures, the documents and the summary. What is
checked is that the stages fit together and that what they write is what the protocol says; the
numbers themselves mean nothing.

Nothing here may touch the recorded study. The defaults of `study.search` and `study.evaluate` are
bound when they are defined, so the fixture replaces them, and every write is refused if it would
land in `docs/arena_v2` or `arena_v2_work`.
"""

from __future__ import annotations

import json
import shutil
import sys
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from prometheus.arena.v2 import networks, problems, statistics, study, verification

pytest.importorskip("optuna")
pytest.importorskip("statsmodels")
pytest.importorskip("matplotlib")

from prometheus.arena.v2 import (  # noqa: E402
    __main__ as entry,
)
from prometheus.arena.v2 import (  # noqa: E402
    documents,
    econometric,
    extensions,
    figures,
    large,
    models,
    report,
)

SEARCHED = (
    "ridge",
    "xgboost",
    "mlp",
    "gru",
    "deepar",
    "hybrid_mlp",
    "vqc",
    "quantum_kernel",
    "mlp_pc4",
    "ridge_pc4",
    "xgboost_pc4",
)
NAMES = (*problems.PANELS, *problems.EXPLORATORY)
RECORDED = (study.OUTPUT.resolve(), study.WORK.resolve())


@dataclass
class Run:
    root: Path
    output: Path
    work: Path
    control: dict[str, problems.Problem]


def _variants(base: problems.Problem) -> dict[str, problems.Problem]:
    out: dict[str, problems.Problem] = {}
    for name in NAMES:
        track = "N" if name in problems.PANELS else "E"
        problem = replace(base, name=name, track=track)
        if name == "e_recession":
            label = (problem.target > 0.4).astype(float)
            problem = replace(
                problem,
                kind="classification",
                target=label,
                basic={"base_rate": np.full(len(label), float(label[problem.train].mean()))},
                values={},
                target_channel=None,
            )
        out[name] = problem
    return out


def _searched(problem: problems.Problem) -> tuple[str, ...]:
    """DeepAR forecasts a target's own history, which a classification does not have."""
    return tuple(
        m
        for m in SEARCHED
        if problem.target_channel is not None or m not in networks.NEEDS_TARGET_HISTORY
    )


def _econometric(problem: problems.Problem) -> tuple[str, ...]:
    """The slow ARIMA search is run on one problem only; the others are tested directly."""
    if problem.kind == "classification":
        return ("logit", "probit")
    return ("ets", "ar", "arima") if problem.name == "n1_inflation" else ("ets", "ar")


def _guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse any write into the recorded study, whatever a default argument says."""
    original = study._write

    def checked(path: Path, value: Any) -> None:
        if any(r in Path(path).resolve().parents for r in RECORDED):
            raise AssertionError(f"a test tried to write {path}")
        original(path, value)

    monkeypatch.setattr(study, "_write", checked)


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Run]:
    root = tmp_path_factory.mktemp("arena")
    output, work = root / "arena_v2", root / "work"
    base = verification.control_problem("linear", series=2, months=380)
    control = _variants(base)
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    with pytest.MonkeyPatch.context() as mp:
        _guard(mp)
        mp.setattr(problems, "build", lambda name: control[name])
        mp.setattr(models, "searched_models", _searched)
        mp.setattr(econometric, "models_for", _econometric)
        mp.setattr(study, "OUTPUT", output)
        mp.setattr(study, "SELECTION", output / "manifests" / "selection")
        mp.setattr(study, "CHAMPIONS", output / "manifests" / "champions.json")
        mp.setattr(study, "WORK", work)
        mp.setattr(study, "SEEDS", (0, 1))
        mp.setattr(study, "TRIALS_A", 2)
        mp.setattr(study, "EPOCHS_A", 2)
        mp.setattr(statistics, "RESAMPLES", 300)
        mp.setitem(study.search.__kwdefaults__, "directory", output / "manifests" / "selection")
        mp.setitem(study.evaluate.__kwdefaults__, "work", work)
        mp.setitem(
            study.evaluate.__kwdefaults__, "selection_dir", output / "manifests" / "selection"
        )
        # the stages, as the command line runs them, one process
        for stage in ("search", "evaluate"):
            for problem_name, model in entry._jobs(stage, list(NAMES), None):
                seconds, error = study.run_job(stage, problem_name, model, 2, 3)
                assert error == "", f"{stage} {problem_name}/{model}: {error}"
            if stage == "search":
                study.champions(NAMES)
        yield Run(root, output, work, control)
    torch.set_num_threads(before)


def test_every_job_leaves_a_selection_and_an_evaluation(run: Run) -> None:
    selection = run.output / "manifests" / "selection"
    for name in ("n1_inflation", "e_recession"):
        written = {p.name for p in selection.glob(f"{name}__*.json")}
        assert f"{name}__ridge.json" in written and f"{name}__vqc.json" in written
        one = json.loads((selection / f"{name}__mlp.json").read_text(encoding="utf-8"))
        assert one["B"]["max_epochs"] == 3 and one["A"]["max_epochs"] == 2
        assert len(one["trials"]) == 2
    assert not list((run.work / "evaluation").glob("*__nothing*"))
    stored = np.load(run.work / "evaluation" / "n2_volatility__hybrid_mlp.npz")
    # the circuit, a frozen circuit, a classical layer, none, and no bottleneck, two seeds each
    assert {k.split("|")[1] for k in stored.files if k.startswith("test|")} >= {
        "hybrid_mlp",
        "hybrid_mlp:frozen",
        "hybrid_mlp:classical",
        "hybrid_mlp:no_circuit",
        "hybrid_mlp:no_bottleneck",
    }


def test_the_champions_are_named_from_validation_losses_alone(run: Run) -> None:
    named = json.loads((run.output / "manifests" / "champions.json").read_text(encoding="utf-8"))
    assert set(named) == set(NAMES)
    chosen = named["n1_inflation"]
    losses = chosen["validation_losses"]
    assert chosen["H"].startswith("hybrid_") and chosen["K"] == f"{chosen['H']}:classical"
    assert losses[chosen["D"]] == min(losses[m] for m in ("mlp", "gru", "deepar"))
    assert losses[chosen["C"]] == min(
        v for m, v in losses.items() if models.family(m) in ("basic", "econometric", "ml")
    )


def test_a_finished_job_is_not_listed_again(run: Run) -> None:
    assert entry._jobs("search", ["n3_return"], None) == []
    assert entry._jobs("evaluate", ["n3_return"], ["mlp"]) == []


def test_the_command_line_names_problems_and_runs_the_champions_stage(
    run: Run, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert entry._problems(["panels"]) == list(problems.PANELS)
    assert entry._problems(["all", "n1_inflation"])[-1] == "n1_inflation"
    _guard(monkeypatch)
    monkeypatch.setattr(study, "CHAMPIONS", run.output / "manifests" / "champions.json")
    assert entry.main(["champions", "--problems", "n3_return"]) == 0
    assert "n3_return" in capsys.readouterr().out


class _SameProcess:
    """A pool that runs each job where it is called, so that nothing is spawned."""

    def __init__(self, *_: Any, **__: Any) -> None: ...

    def __enter__(self) -> _SameProcess:
        return self

    def __exit__(self, *_: Any) -> None: ...

    def submit(self, function: Any, *args: Any) -> Any:
        from concurrent.futures import Future

        future: Future[Any] = Future()
        future.set_result(function(*args))
        return future


def test_the_command_line_reports_a_failed_job_and_a_finished_stage(
    run: Run, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(entry, "ProcessPoolExecutor", _SameProcess)
    monkeypatch.setattr(entry, "as_completed", lambda futures: list(futures))
    monkeypatch.setattr(study, "run_job", lambda *a: (1.0, "Traceback: broken"))
    monkeypatch.setattr(entry, "_jobs", lambda *a: [("n1_inflation", "ridge")])
    assert entry.main(["search", "--workers", "1"]) == 1
    out = capsys.readouterr().out
    assert "FAILED" in out and "Traceback: broken" in out
    monkeypatch.setattr(study, "run_job", lambda *a: (1.0, ""))
    assert entry.main(["evaluate", "--workers", "1"]) == 0
    assert "done" in capsys.readouterr().out


def test_testing_a_stage_before_its_selection_is_refused(
    run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(study, "CHAMPIONS", run.root / "nothing.json")
    with pytest.raises(ValueError, match="not named yet"):
        study.evaluate("n1_inflation", "ridge", work=run.root / "w", selection_dir=run.root)
    monkeypatch.undo()


@pytest.fixture(scope="module")
def reported(run: Run) -> Path:
    with pytest.MonkeyPatch.context() as mp:
        _guard(mp)
        mp.setattr(problems, "build", lambda name: run.control[name])
        mp.setattr(study, "OUTPUT", run.output)
        mp.setattr(study, "SELECTION", run.output / "manifests" / "selection")
        mp.setattr(study, "CHAMPIONS", run.output / "manifests" / "champions.json")
        mp.setattr(study, "WORK", run.work)
        mp.setattr(statistics, "RESAMPLES", 300)
        report.build(run.output, run.work)
    return run.output / "results"


def test_the_report_writes_every_result_file(reported: Path) -> None:
    for name in (
        "classical_results",
        "deep_learning_results",
        "hybrid_results",
        "quantum_results",
        "statistical_comparisons",
        "ablation_results",
        "classification_metrics",
        "computational_costs",
    ):
        assert json.loads((reported / f"{name}.json").read_text(encoding="utf-8"))
    assert (reported / "predictions" / "n1_inflation.npz").is_file()


def test_the_six_hypotheses_are_corrected_together_and_decided(reported: Path) -> None:
    compared = json.loads((reported / "statistical_comparisons.json").read_text("utf-8"))
    six = compared["hypotheses"]
    assert list(six) == ["H1", "H2", "H3", "H4", "H5", "H6"]
    for result in six.values():
        assert result["decision"] in ("better", "worse", "equivalent", "inconclusive")
        assert result["p_holm"] >= result["p_value"]
    assert compared["problems"]["n1_inflation"]["block_lengths"].keys() == {"6", "12", "24"}


def test_a_return_panel_reports_directions_and_a_volatility_panel_reports_qlike(
    reported: Path,
) -> None:
    classical = json.loads((reported / "classical_results.json").read_text("utf-8"))
    deep = json.loads((reported / "deep_learning_results.json").read_text("utf-8"))
    assert "directional_accuracy" in deep["n3_return"]["models"]["mlp"]
    assert "qlike" in deep["n2_volatility"]["models"]["mlp"]
    assert "qlike" not in deep["n1_inflation"]["models"]["mlp"]
    assert set(classical["n1_inflation"]["models"]) >= {"ridge", "arima", "persistence"}


def test_the_recession_problem_is_scored_as_a_classification(reported: Path) -> None:
    scores = json.loads((reported / "classification_metrics.json").read_text("utf-8"))
    one = scores["models"]["mlp"]
    assert 0.0 <= one["roc_auc"] <= 1.0 and 0.0 <= one["brier"] <= 1.0
    assert one["calibration"] and "at_threshold.f1" in one and "at_half.mcc" in one
    assert scores["prevalence"]["test"] > 0.0
    assert scores["test_samples"] > 0


def test_the_ablations_and_the_costs_are_written_for_every_problem(reported: Path) -> None:
    ablated = json.loads((reported / "ablation_results.json").read_text("utf-8"))
    cost = json.loads((reported / "computational_costs.json").read_text("utf-8"))
    for name in NAMES:
        arms = ablated[name]["hybrid"]["losses"]["hybrid_mlp"]
        assert set(arms) == {"trainable", "frozen", "classical", "no_circuit", "no_bottleneck"}
        assert ablated[name]["circuit_only"]
        assert cost[name]["mlp"]["parameters"] > 0
        assert cost[name]["ridge"]["search_seconds"] >= 0.0
    assert cost["n1_inflation"]["mlp"]["epochs"] > 0


def test_a_missing_prediction_stops_the_report(run: Run, tmp_path: Path) -> None:
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(problems, "build", lambda name: run.control[name])
        mp.setattr(study, "CHAMPIONS", run.output / "manifests" / "champions.json")
        with pytest.raises(ValueError, match="no predictions for"):
            report.load("n1_inflation", tmp_path)


@pytest.fixture(scope="module")
def drawn(run: Run, reported: Path) -> Path:
    out = run.root / "figures"
    with pytest.MonkeyPatch.context() as mp:
        _guard(mp)
        mp.setattr(problems, "build", lambda name: run.control[name])
        mp.setattr(models, "searched_models", _searched)
        mp.setattr(study, "OUTPUT", run.output)
        mp.setattr(study, "SELECTION", run.output / "manifests" / "selection")
        mp.setattr(study, "CHAMPIONS", run.output / "manifests" / "champions.json")
        mp.setattr(study, "WORK", run.work)
        mp.setattr(figures, "RESULTS", reported)
        mp.setattr(figures, "FIGURES", out)
        # the first arena's recorded training audit, read as it is; the size experiment, made up
        shutil.copy(RECORDED[0] / "results" / "v1_training_audit.json", reported)
        sizes = (1, 3, 18)
        (reported / "size_experiment.json").write_text(
            json.dumps(
                {
                    "models": ["dilated_cnn", "svr"],
                    "sizes": list(sizes),
                    "test_loss": {
                        m: {str(n): {"loss": 0.5 + 0.1 / n, "per_country": [0.5]} for n in sizes}
                        for m in ("dilated_cnn", "svr")
                    },
                }
            ),
            encoding="utf-8",
        )
        figures.main()
    return out


def test_every_figure_is_drawn(drawn: Path) -> None:
    names = {p.name for p in drawn.glob("*.png")}
    assert {"hypotheses.png", "ablations.png", "circuit.png", "recession_curves.png"} <= names
    assert "losses_n1_inflation.png" in names and "pareto_e_volatility.png" in names
    assert all((drawn / n).stat().st_size > 1000 for n in names)


def test_a_figure_needs_its_results(tmp_path: Path) -> None:
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(figures, "RESULTS", tmp_path)
        with pytest.raises(FileNotFoundError):
            figures._read("computational_costs.json")


@pytest.fixture(scope="module")
def written(run: Run, reported: Path) -> Path:
    with pytest.MonkeyPatch.context() as mp:
        _guard(mp)
        mp.setattr(problems, "build", lambda name: run.control[name])
        mp.setattr(models, "searched_models", _searched)
        mp.setattr(study, "OUTPUT", run.output)
        mp.setattr(study, "SELECTION", run.output / "manifests" / "selection")
        mp.setattr(study, "CHAMPIONS", run.output / "manifests" / "champions.json")
        mp.setattr(study, "WORK", run.work)
        mp.setattr(documents, "OUTPUT", run.output)
        documents.main()
    return run.output


def test_the_documents_are_written_from_the_results(written: Path) -> None:
    for name in (
        "MODEL_ARCHITECTURES.md",
        "DATASET_INVENTORY.md",
        "HYPERPARAMETER_SEARCH.md",
        "STATISTICAL_ANALYSIS.md",
        "COMPUTATIONAL_COST.md",
    ):
        text = (written / name).read_text(encoding="utf-8")
        assert text.startswith(documents.GENERATED) and len(text) > 500
    assert list((written / "tables").glob("leaderboard_*.md"))
    assert "H1" in (written / "tables" / "hypotheses.md").read_text(encoding="utf-8")


def test_a_table_is_a_markdown_table() -> None:
    assert documents.table(["a", "b"], [[1, 2], ["x", 3.5]]).splitlines() == [
        "| a | b |",
        "| --- | --- |",
        "| 1 | 2 |",
        "| x | 3.5 |",
    ]


def test_the_report_stage_builds_the_report_and_says_where_it_went(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from prometheus.arena.v2 import report as report_module

    monkeypatch.setattr(report_module, "build", lambda: None)
    assert entry.main(["report"]) == 0
    assert "written" in capsys.readouterr().out


# the two secondary experiments ----------------------------------------------------------------


def _same_process(function: Any, jobs: list[Any], workers: int) -> list[Any]:
    return [function(job) for job in jobs]


@pytest.fixture
def extended(run: Run, monkeypatch: pytest.MonkeyPatch) -> Run:
    """The experiments read the selection files of the run above, in this process."""
    monkeypatch.setattr(problems, "build", lambda name: run.control[name])
    monkeypatch.setattr(study, "CHAMPIONS", run.output / "manifests" / "champions.json")
    monkeypatch.setattr(
        study.read_selection, "__defaults__", (run.output / "manifests" / "selection",)
    )
    monkeypatch.setattr(extensions, "_pool", _same_process)
    monkeypatch.setattr(extensions, "SEEDS", (0,))
    return run


def test_a_test_year_is_predicted_from_everything_before_it(run: Run) -> None:
    control = run.control["n1_inflation"]
    month = control.target_month
    held = extensions.year_problem(control, 2010, hold_out=True)
    free = extensions.year_problem(control, 2010, hold_out=False)
    assert {str(m)[:4] for m in month[held.test]} == {"2010"}
    assert month[held.train].max() < month[held.validation].min()
    assert set(held.validation) <= set(free.train) and month[free.train].max() < np.datetime64(
        "2010-01", "M"
    )
    assert len(held.validation) and np.array_equal(held.test, free.test)


def test_the_walk_forward_refits_every_year_and_compares_the_four_named_models(
    extended: Run,
) -> None:
    result = extensions.walk_forward(1)
    assert set(result) == set(problems.PANELS)
    for outcome in result.values():
        assert set(outcome["models"]) == {"C", "D", "H", "K"}
        assert all(v > 0.0 for v in outcome["test_loss"].values())
        for key in ("D_against_C", "H_against_K"):
            assert 0.0 < outcome[key]["p_value"] <= 1.0


def test_a_size_problem_trains_on_a_run_of_neighbours_and_tests_on_the_first(run: Run) -> None:
    control = run.control["n1_inflation"]
    one = extensions.size_problem(control, 1, 1)
    both = extensions.size_problem(control, 1, 2)
    assert set(control.series[one.train]) == {1} and set(control.series[one.test]) == {1}
    assert set(control.series[both.train]) == {0, 1}
    scaled = extensions._scaled_for(one)
    assert scaled.x.shape[0] == len(control.target) and np.isfinite(scaled.y).all()
    assert (scaled.scale[control.series == 0] == 1.0).all()  # the series that never trained


def test_the_size_experiment_scores_every_size_on_the_same_series(extended: Run) -> None:
    from pytest import MonkeyPatch

    with MonkeyPatch.context() as mp:
        mp.setattr(extensions, "SIZES", (1, 2))
        result = extensions.size_experiment(1)
    assert result["sizes"] == [1, 2] and len(result["models"]) == 3
    for curve in result["test_loss"].values():
        assert set(curve) == {"1", "2"}
        assert all(len(c["per_country"]) == 2 and c["loss"] > 0.0 for c in curve.values())


def test_the_extensions_command_writes_each_experiment_it_is_asked_for(
    run: Run, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(study, "OUTPUT", tmp_path)
    monkeypatch.setattr(extensions, "walk_forward", lambda workers: {"walk": workers})
    monkeypatch.setattr(extensions, "size_experiment", lambda workers: {"size": workers})
    for experiment, expected in (
        ("walk_forward", {"walk_forward.json"}),
        ("size", {"walk_forward.json", "size_experiment.json"}),
    ):
        monkeypatch.setattr(sys, "argv", ["extensions", experiment, "--workers", "2"])
        extensions.main()
        assert {p.name for p in (tmp_path / "results").iterdir()} == expected
    (tmp_path / "results" / "walk_forward.json").unlink()
    (tmp_path / "results" / "size_experiment.json").unlink()
    monkeypatch.setattr(sys, "argv", ["extensions", "both"])
    extensions.main()
    assert len(list((tmp_path / "results").iterdir())) == 2


def test_the_pool_runs_jobs_in_separate_processes_and_reports_progress(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert extensions._pool(abs, [-1, -2, -3], 1) == [1, 2, 3]
    assert "[3/3]" in capsys.readouterr().out


# track L ---------------------------------------------------------------------------------------


@pytest.fixture
def planned(extended: Run, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Track L's folders in a temporary place, and its draws cut to what the small run has."""
    monkeypatch.setattr(large, "PLAN", tmp_path / "large_plan.json")
    monkeypatch.setattr(large, "SELECTION_L", tmp_path / "selection_large")
    monkeypatch.setattr(large, "SELECTION_L3000", tmp_path / "selection_large_3000")
    monkeypatch.setattr(large, "CHECKPOINTS", tmp_path / "search_large")
    monkeypatch.setattr(large, "EPOCHS_L", 3)
    monkeypatch.setattr(large, "TRIALS_L", 3)
    monkeypatch.setattr(large, "TRIALS_CHEAP", 4)
    monkeypatch.setattr(large, "CURVE", (2, 3, 4))
    monkeypatch.setattr(study, "TRIALS_B", 2)
    return tmp_path


def test_the_plan_runs_cheap_models_first_and_ranks_deep_ones_by_validation_loss(
    planned: Path,
) -> None:
    made = large.plan()
    stages = [j["stage"] for j in made["jobs"]]
    assert stages == sorted(stages) and set(stages) == {0, 1, 2, 3}
    first = [j for j in made["jobs"] if j["problem"] == "n1_inflation"]
    by_stage = {s: {j["model"] for j in first if j["stage"] == s} for s in (0, 1, 2, 3)}
    assert by_stage[0] == {"ridge", "xgboost", "mlp_pc4", "ridge_pc4", "xgboost_pc4"}
    assert by_stage[1] == {"mlp", "gru", "deepar", "hybrid_mlp"}
    assert by_stage[2] == {"vqc", "quantum_kernel"} and by_stage[3] == {"ridge", "xgboost"}
    assert {j["trials"] for j in first if j["stage"] == 3} == {4}
    assert {j["trials"] for j in first if j["stage"] != 3} == {3}
    for stage in (0, 1, 2):  # inside a stage, the longest search first
        seconds = [j["track_b_seconds"] for j in made["jobs"] if j["stage"] == stage]
        assert seconds[: len(seconds) // 3] == sorted(seconds[: len(seconds) // 3], reverse=True)


def test_a_job_continues_the_track_b_search_and_records_the_curve(planned: Path) -> None:
    seconds, error = large.run_job("n2_volatility", "ridge", 3, 0)
    assert error == "" and seconds > 0.0
    written = json.loads(
        (planned / "selection_large" / "n2_volatility__ridge.json").read_text(encoding="utf-8")
    )
    assert "trials" not in written and len(written["trial_validation_losses"]) == 3
    assert [p["draws"] for p in written["curve"]] == [2, 3]
    assert written["prefix_matches_track_b"] is True and written["failed_trials"] == 0
    # the track B journal was carried over: its two trials were replayed, not fitted again
    assert written["replayed_trials"] == 2


def test_a_job_that_fails_is_reported_and_leaves_no_file(
    planned: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seconds, error = large.run_job("n2_volatility", "nothing", 3, 0)
    assert "Traceback" in error and not (planned / "selection_large").exists()


def test_the_curve_names_the_best_setting_among_the_first_draws() -> None:
    trials = [
        {"number": 0, "params": {"a": 0}, "validation_loss": 0.9},
        {"number": 1, "params": {"a": 1}, "error": "failed"},
        {"number": 2, "params": {"a": 2}, "validation_loss": 0.4},
        {"number": 3, "params": {"a": 3}, "validation_loss": 0.5},
    ]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(large, "CURVE", (1, 2, 4, 9))
        points = large.curve_points(trials)
        assert [(p["draws"], p["trial"]) for p in points] == [(1, 0), (2, 0), (4, 2)]
        assert large.curve_points([{"number": 0, "params": {}, "error": "x"}]) == []
        mp.setattr(study, "TRIALS_B", 1)
        reference = {"B": {"params": {"a": 0}, "validation_loss": 0.9}}
        kept = large.compact({"trials": trials}, reference)
        assert kept["prefix_matches_track_b"] is True and kept["failed_trials"] == 1
        other = large.compact({"trials": trials}, {"B": {"params": {"a": 5}, "validation_loss": 1}})
        assert other["prefix_matches_track_b"] is False


def test_the_plan_command_writes_the_plan_and_the_search_command_runs_what_is_left(
    planned: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(SystemExit, match="no plan"):
        large.pending()
    assert large.main(["plan"]) == 0
    assert "stage 3:" in capsys.readouterr().out and (planned / "large_plan.json").is_file()
    every = large.pending()
    assert {j["stage"] for j in every} == {0, 1, 2, 3}
    assert {j["stage"] for j in large.pending([3])} == {3}
    monkeypatch.setattr(large, "ProcessPoolExecutor", _SameProcess)
    monkeypatch.setattr(large, "as_completed", lambda futures: list(futures))
    assert large.main(["search", "--workers", "1", "--stages", "3"]) == 0
    out = capsys.readouterr().out
    assert "done" in out and "FAILED" not in out
    assert len(list((planned / "selection_large_3000").glob("*.json"))) == 6  # 2 models, 3 panels
    assert {j["stage"] for j in large.pending()} == {0, 1, 2}  # stage 3 is finished
    monkeypatch.setattr(large, "run_job", lambda *a: (1.0, "Traceback: broken"))
    assert large.main(["search", "--workers", "1", "--stages", "0"]) == 1
    assert "FAILED" in capsys.readouterr().out


def test_the_entry_point_hands_over_to_the_module(
    planned: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import runpy

    monkeypatch.setattr(large, "main", lambda: 0)
    monkeypatch.setattr(sys, "argv", ["large_cli"])
    with pytest.raises(SystemExit) as stopped:
        runpy.run_module("prometheus.arena.v2.large_cli", run_name="__main__")
    assert stopped.value.code == 0
