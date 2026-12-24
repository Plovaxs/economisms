"""Track T panel T15: the sentiment class of a financial sentence (FiQA + Financial PhraseBank).

The Kaggle file merges sources and agreement levels, so the same sentence can appear more than once,
mostly with different labels. Each sentence is kept once; a sentence whose copies disagree has no
agreed label and is dropped (both are counted in the manifest). The split is stratified at random
(protocol section 2, exceptions; seed 0), after the duplicates are gone, so no sentence is in two
parts.

The panel is not an arena `Problem`: text models read the sentences. The theory-derived inputs
(section 8.1) are the Loughran-McDonald word-class shares of each sentence.
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from prometheus.selection.panels.core import (
    DATA,
    PANEL_MANIFESTS,
    PROTOCOL,
    DataError,
    StratifiedSplit,
    checked_bytes,
    source_digests,
    stratified_split,
    write_manifest,
    zip_member,
)

SENTIMENT_FILE = "kaggle_financial_sentiment.zip"
SENTIMENT_MEMBER = "data.csv"
LEXICON_FILE = "loughran_mcdonald_master_dictionary_1993_2025.csv"
CLASSES = ("negative", "neutral", "positive")
WORD_CLASSES = (
    "Negative",
    "Positive",
    "Uncertainty",
    "Litigious",
    "Strong_Modal",
    "Weak_Modal",
    "Constraining",
)
SEED = 0
_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


@dataclass(frozen=True)
class TextPanel:
    id: str
    name: str
    title: str
    sentences: tuple[str, ...]
    labels: np.ndarray
    """Index into `CLASSES`."""
    lexicon: np.ndarray
    """(n, len(WORD_CLASSES)): share of each sentence's words in each Loughran-McDonald class."""
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    split: StratifiedSplit
    basic: Mapping[str, np.ndarray]
    """(n, 3) class probabilities of each basic rule."""
    removed: Mapping[str, int]
    sources: tuple[str, ...]


def read_sentences(payload: bytes) -> tuple[list[str], list[str]]:
    rows = list(csv.reader(io.StringIO(zip_member(payload, SENTIMENT_MEMBER).decode("utf-8"))))
    if not rows or rows[0] != ["Sentence", "Sentiment"]:
        raise DataError(f"{SENTIMENT_MEMBER}: unexpected header")
    if any(len(row) != 2 for row in rows[1:]):
        raise DataError(f"{SENTIMENT_MEMBER}: a row does not have two fields")
    labels = [row[1] for row in rows[1:]]
    if set(labels) - set(CLASSES):
        raise DataError(f"{SENTIMENT_MEMBER}: unknown classes {sorted(set(labels) - set(CLASSES))}")
    return [row[0] for row in rows[1:]], labels


def deduplicate(
    sentences: Sequence[str], labels: Sequence[str]
) -> tuple[list[str], list[str], dict[str, int]]:
    """One copy per sentence (first appearance order); sentences whose copies disagree dropped."""
    seen: dict[str, set[str]] = {}
    for sentence, label in zip(sentences, labels, strict=True):
        seen.setdefault(sentence, set()).add(label)
    kept = [(s, next(iter(v))) for s, v in seen.items() if len(v) == 1]
    removed = {
        "rows": len(sentences),
        "duplicate_copies_removed": len(sentences) - len(seen),
        "sentences_with_conflicting_labels_dropped": sum(len(v) > 1 for v in seen.values()),
    }
    return [s for s, _ in kept], [label for _, label in kept], removed


def read_lexicon(payload: bytes) -> dict[str, tuple[bool, ...]]:
    """Word -> membership of each class in `WORD_CLASSES` (a positive year: added; zero or a
    negative year: not in the class, or removed)."""
    rows = csv.DictReader(io.StringIO(payload.decode("utf-8")))
    if rows.fieldnames is None or set(("Word", *WORD_CLASSES)) - set(rows.fieldnames):
        raise DataError(f"{LEXICON_FILE}: missing columns")
    out = {}
    for row in rows:
        flags = tuple(int(float(row[c] or 0)) > 0 for c in WORD_CLASSES)
        if any(flags):
            out[row["Word"].upper()] = flags
    return out


def lexicon_shares(sentences: Sequence[str], lexicon: Mapping[str, tuple[bool, ...]]) -> np.ndarray:
    out = np.zeros((len(sentences), len(WORD_CLASSES)))
    for i, sentence in enumerate(sentences):
        words = [w.upper() for w in _WORD.findall(sentence)]
        if not words:
            continue
        for word in words:
            flags = lexicon.get(word)
            if flags:
                out[i] += np.array(flags, dtype=float)
        out[i] /= len(words)
    return out


def build_t15(data_dir: Path = DATA) -> TextPanel:
    sentences, names = read_sentences(checked_bytes(SENTIMENT_FILE, data_dir))
    sentences, names, removed = deduplicate(sentences, names)
    labels = np.array([CLASSES.index(n) for n in names])
    train, validation, test, split = stratified_split(labels.astype(float), SEED)
    shares = lexicon_shares(sentences, read_lexicon(checked_bytes(LEXICON_FILE, data_dir)))
    frequencies = np.bincount(labels[train], minlength=len(CLASSES)) / len(train)
    majority = np.zeros(len(CLASSES))
    majority[int(np.argmax(frequencies))] = 1.0
    n = len(labels)
    return TextPanel(
        id="T15",
        name="t15_sentiment",
        title="Sentiment class of a financial sentence (FiQA + Financial PhraseBank)",
        sentences=tuple(sentences),
        labels=labels,
        lexicon=shares,
        train=train,
        validation=validation,
        test=test,
        split=split,
        basic={
            "majority_class": np.tile(majority, (n, 1)),
            "class_frequencies": np.tile(frequencies, (n, 1)),
        },
        removed=removed,
        sources=(SENTIMENT_FILE, LEXICON_FILE),
    )


def fingerprint(panel: TextPanel) -> str:
    digest = hashlib.sha256()
    for sentence, label in zip(panel.sentences, panel.labels.tolist(), strict=True):
        digest.update(f"{label}\t{sentence}\n".encode())
    for part in (panel.train, panel.validation, panel.test):
        digest.update(np.ascontiguousarray(part).tobytes())
    return digest.hexdigest()


def manifest(panel: TextPanel) -> dict[str, object]:
    """No sentence and no label sequence is written: counts and digests only."""
    training = np.bincount(panel.labels[panel.train], minlength=len(CLASSES))
    return {
        "panel": panel.id,
        "problem": panel.name,
        "title": panel.title,
        "protocol": PROTOCOL,
        "kind": "text classification",
        "classes": list(CLASSES),
        "training_class_counts": dict(zip(CLASSES, training.tolist(), strict=True)),
        "split": panel.split.as_dict(),
        "samples": {
            "train": len(panel.train),
            "validation": len(panel.validation),
            "test": len(panel.test),
        },
        "removed": dict(panel.removed),
        "channels": [
            {
                "name": f"lm_{c.lower()}",
                "group": "E",
                "scaled": True,
                "definition": f"share of the sentence's words in the Loughran-McDonald {c} class",
            }
            for c in WORD_CLASSES
        ],
        "basic_rules": sorted(panel.basic),
        "sources": dict(sorted(source_digests(panel.sources).items())),
        "lookahead_check": {"cuts": [], "problems": 0, "note": "sentences have no time order"},
        "timing": [
            "no time order: duplicates removed before a stratified random split, so no sentence "
            "is in two parts",
            "no pretrained language model is used (protocol section 3)",
        ],
        "fingerprint_sha256": fingerprint(panel),
        "note": "Written before any model was fitted on this panel. Research evidence only.",
    }


def record(
    directory: Path = PANEL_MANIFESTS, write: bool = True, data_dir: Path = DATA
) -> dict[str, object]:
    entry = manifest(build_t15(data_dir))
    if write:
        write_manifest(entry, directory)
    return entry
