"""T15's text models on a small synthetic panel (few epochs; the real search runs in January)."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest
import torch

from prometheus.selection import textmodels as tm
from prometheus.selection.panels import core, text
from tests.unit import track_t_synthetic as synthetic


@pytest.fixture(scope="module")
def panel(tmp_path_factory: pytest.TempPathFactory) -> text.TextPanel:
    folder = tmp_path_factory.mktemp("text")
    listing = {}
    for name, payload in {
        text.SENTIMENT_FILE: synthetic.sentiment_zip(240),
        text.LEXICON_FILE: synthetic.lm_dictionary(),
    }.items():
        (folder / name).write_bytes(payload)
        listing[name] = {"sha256": hashlib.sha256(payload).hexdigest()}
    manifest = folder / "manifest.json"
    manifest.write_text(json.dumps({"files": listing}))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(core, "DATA_MANIFEST", manifest)
        return text.build_t15(folder)


NEURAL_PARAMS = {
    "embedding": 32,
    "dropout": 0.1,
    "learning_rate": 5e-3,
    "weight_decay": 1e-4,
    "batch": 32,
    "filters": 16,
    "hidden": 16,
    "layers": 1,
    "heads": 2,
    "n_qubits": 3,
    "q_layers": 2,
}


def test_brier_and_scores() -> None:
    labels = np.array([0, 1, 2, 1])
    perfect = np.eye(3)[labels]
    assert tm.brier(perfect, labels) == 0.0
    assert np.isclose(tm.brier(np.full((4, 3), 1 / 3), labels), 2 / 3)
    got = tm.scores(perfect, labels)
    assert got["accuracy"] == 1.0 and got["macro_f1"] == 1.0 and got["recall_negative"] == 1.0
    assert got["log_loss"] < 1e-9


def test_the_vocabulary_comes_from_the_given_sentences_only() -> None:
    vocabulary = tm.Vocabulary.fit(["Profit rose", "profit fell", "Loss"], min_count=2)
    assert dict(vocabulary.index) == {"profit": 2} and len(vocabulary) == 3
    encoded = vocabulary.encode(["profit unknownword", ""], length=4)
    assert encoded.tolist() == [[2, 1, 0, 0], [1, 0, 0, 0]]


@pytest.mark.parametrize("name", tm.LINEAR)
def test_tfidf_models_give_probabilities(panel: text.TextPanel, name: str) -> None:
    params = {"ngram_max": 2, "min_df": 1, "sublinear_tf": True, "c": 1.0, "learning_rate": 0.1}
    params |= {"leaves": 8, "rounds": 30, "min_leaf": 5, "colsample": 0.8}
    for lexicon in (True, False):
        found = tm.fit(panel, name, params, 0, lexicon=lexicon)
        probabilities = found.predict(panel.validation)
        assert probabilities.shape == (len(panel.validation), 3)
        assert np.allclose(probabilities.sum(axis=1), 1.0)
        assert 0.0 <= found.validation_loss < 2.0


@pytest.mark.parametrize("name", tm.NEURAL)
def test_networks_train_and_stop_early(panel: text.TextPanel, name: str) -> None:
    torch.set_num_threads(1)
    found = tm.fit(panel, name, NEURAL_PARAMS, 0, max_epochs=4, patience=2)
    probabilities = found.predict(panel.validation)
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)
    assert np.isclose(
        found.validation_loss, tm.brier(probabilities, panel.labels[panel.validation])
    )
    assert found.record["stop"] in ("patience", "epoch_limit") and found.record["epochs"] <= 4
    again = tm.fit(panel, name, NEURAL_PARAMS, 0, max_epochs=4, patience=2)
    assert np.allclose(again.predict(panel.validation), probabilities)  # one seed, one result


def test_the_hybrid_and_its_control_have_about_as_many_parameters() -> None:
    hybrid = tm.TextNetwork("hybrid", 50, NEURAL_PARAMS, 7)
    control = tm.TextNetwork("hybrid_classical", 50, NEURAL_PARAMS, 7)
    quantum, classical = tm.circuit_parameters(hybrid), tm.circuit_parameters(control)
    assert quantum == 3 * 2 * 3 and abs(classical - quantum) <= quantum
    ids = torch.tensor([[2, 3, 0, 0]])
    assert hybrid(ids, torch.zeros(1, 7)).shape == (1, 3)


def test_search_draws_and_refits_without_touching_the_test_part(
    panel: text.TextPanel, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[int] = []
    original = tm.fit

    def watched(p: text.TextPanel, name: str, params: dict, seed: int, **kw: object) -> tm.Fitted:
        found = original(p, name, params, seed, **kw)
        predict = found.predict

        def guarded(rows: np.ndarray) -> np.ndarray:
            assert not set(rows.tolist()) & set(p.test.tolist())
            seen.append(len(rows))
            return predict(rows)

        found.predict = guarded
        return found

    monkeypatch.setattr(tm, "fit", watched)
    result = tm.search(panel, "tfidf_logistic", trials=3, random_trials=2)
    assert len(result.trials) == 3 and len(result.refits) == 1  # deterministic: one refit
    assert result.validation_loss == min(t["validation_loss"] for t in result.trials)
    boosted = tm.search(
        panel, "cnn", trials=2, random_trials=2, seeds=(0, 1), max_epochs=2, patience=1
    )
    assert [r["seed"] for r in boosted.refits] == [0, 1] and "macro_f1" in boosted.refits[0]
    assert seen


def test_spaces_and_unknown_models(panel: text.TextPanel) -> None:
    import optuna

    for name in tm.MODELS:
        params = tm.space(optuna.trial.FixedTrial(_fixed(name)), name)
        assert params
    with pytest.raises(ValueError, match="unknown text model"):
        tm.fit(panel, "bert", {}, 0)
    rules = tm.basic_scores(panel)
    assert set(rules) == {"majority_class", "class_frequencies"}


def _fixed(name: str) -> dict[str, object]:
    out: dict[str, object] = {"ngram_max": 1, "min_df": 1, "sublinear_tf": True, "c": 1.0}
    out |= {"learning_rate": 0.01, "leaves": 8, "rounds": 50, "min_leaf": 5, "colsample": 0.5}
    out |= {k: v for k, v in NEURAL_PARAMS.items() if k != "learning_rate"}
    out |= {"embedding": 32, "batch": 32, "filters": 32, "hidden": 32}
    return out


def test_a_search_whose_every_trial_fails_says_so(
    panel: text.TextPanel, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tm, "fit", lambda *a, **k: tm.Fitted(lambda rows: rows, float("inf")))
    with pytest.raises(ValueError, match="every trial failed"):
        tm.search(panel, "tfidf_logistic", trials=1, random_trials=1)


def test_a_diverging_network_reports_an_infinite_loss(
    panel: text.TextPanel, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        tm.nn.functional, "cross_entropy", lambda *a, **k: torch.tensor(float("nan"))
    )
    found = tm.fit(panel, "cnn", NEURAL_PARAMS, 0, max_epochs=3, patience=1)
    assert found.validation_loss == float("inf") and found.record["stop"] == "diverged"
