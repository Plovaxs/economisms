"""Track T panel T15 (sentence sentiment) on synthetic data in the real files' layouts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from prometheus.selection.panels import core, text
from tests.unit import track_t_synthetic as synthetic


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "data"
    folder.mkdir()
    listing = {}
    for name, payload in {
        text.SENTIMENT_FILE: synthetic.sentiment_zip(),
        text.LEXICON_FILE: synthetic.lm_dictionary(),
    }.items():
        (folder / name).write_bytes(payload)
        listing[name] = {"sha256": hashlib.sha256(payload).hexdigest()}
    manifest = tmp_path / "track_t_data.json"
    manifest.write_text(json.dumps({"files": listing}), encoding="utf-8")
    monkeypatch.setattr(core, "DATA_MANIFEST", manifest)
    return folder


def test_duplicates_are_removed_and_conflicts_dropped() -> None:
    sentences, labels, removed = text.deduplicate(
        ["a", "b", "a", "c", "c"], ["neutral", "positive", "neutral", "negative", "neutral"]
    )
    assert sentences == ["a", "b"] and labels == ["neutral", "positive"]
    assert removed == {
        "rows": 5,
        "duplicate_copies_removed": 2,
        "sentences_with_conflicting_labels_dropped": 1,
    }


def test_lexicon_shares_count_current_class_members_only() -> None:
    lexicon = text.read_lexicon(synthetic.lm_dictionary())
    assert "COMPANY" not in lexicon and "STRONG" not in lexicon  # no class; removed in 2020
    shares = text.lexicon_shares(["Loss and gain may", "", "Strong"], lexicon)
    negative, positive = text.WORD_CLASSES.index("Negative"), text.WORD_CLASSES.index("Positive")
    uncertainty = text.WORD_CLASSES.index("Uncertainty")
    assert shares[0, negative] == 0.25 and shares[0, positive] == 0.25
    assert shares[0, uncertainty] == 0.25
    assert not shares[1].any() and not shares[2].any()
    with pytest.raises(core.DataError, match="missing columns"):
        text.read_lexicon(b"Word,Negative\nLOSS,2009\n")


def test_t15_splits_unique_sentences_and_records_no_text(data: Path, tmp_path: Path) -> None:
    panel = text.build_t15(data)
    assert len(set(panel.sentences)) == len(panel.sentences) == 300
    assert not any(s.startswith("Conflict") for s in panel.sentences)
    parts = [set(panel.train), set(panel.validation), set(panel.test)]
    assert sum(map(len, parts)) == 300 and not (parts[0] & parts[1] or parts[1] & parts[2])
    for label in range(3):
        n = int(np.sum(panel.labels == label))
        assert np.sum(panel.labels[panel.train] == label) == np.floor(0.6 * n + 0.5)
    assert np.allclose(panel.basic["class_frequencies"].sum(axis=1), 1.0)
    assert panel.basic["majority_class"][0].tolist() == [0.0, 1.0, 0.0]
    entry = text.record(tmp_path / "out", data_dir=data)
    written = (tmp_path / "out" / "T15.json").read_text()
    assert (
        "item" not in written and entry["removed"]["sentences_with_conflicting_labels_dropped"] == 2
    )
    assert text.record(tmp_path / "none", write=False, data_dir=data) == entry
    assert not (tmp_path / "none").exists()


def test_t15_refuses_odd_files() -> None:
    def zipped(body: str) -> bytes:
        return synthetic._zip({text.SENTIMENT_MEMBER: body.encode()})

    with pytest.raises(core.DataError, match="header"):
        text.read_sentences(zipped("Text,Label\na,neutral\n"))
    with pytest.raises(core.DataError, match="two fields"):
        text.read_sentences(zipped("Sentence,Sentiment\na,neutral,x\n"))
    with pytest.raises(core.DataError, match="unknown classes"):
        text.read_sentences(zipped("Sentence,Sentiment\na,bullish\n"))
