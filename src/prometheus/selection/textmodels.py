"""Text models for T15 (protocol section 3, text): their spaces, training, search and scores.

Families: the basic rules (majority class, class frequencies; in the panel); TF-IDF with logistic
regression, a linear SVM (probabilities by Platt scaling on training folds) and gradient boosting
(LightGBM); a CNN, a BiLSTM and a small transformer trained from scratch; and a hybrid (the CNN
encoder, a bottleneck of one angle per qubit, the second arena's variational circuit) with its
classical-layer control (the arena's own substitute of about as many parameters). No pretrained
language model or embedding is used: that would bring outside weights in.

Each model can read the Loughran-McDonald shares as well (`lexicon=True`, the theory-derived
inputs) or the words alone (`lexicon=False`, the TE ablation's input).

The search follows the second arena's: Optuna TPE with seed 100, the first 15 of 30 draws random,
at most 150 epochs with patience 15 on the validation Brier score, then five refit seeds. The
vocabulary, the TF-IDF weights and every scaling come from the training part alone. Nothing here
predicts the test part unless asked to after the champion is committed.
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import nn

from prometheus.arena.v2.circuits import circuit
from prometheus.arena.v2.networks import _substitute
from prometheus.selection.panels.text import CLASSES, TextPanel

SAMPLER_SEED = 100
TRIALS_RANDOM, TRIALS = 15, 30
MAX_EPOCHS, PATIENCE = 150, 15
SEEDS = (0, 1, 2, 3, 4)
MAX_TOKENS = 64
MIN_COUNT = 2
N_CLASSES = len(CLASSES)
LINEAR = ("tfidf_logistic", "tfidf_svm", "tfidf_boosting")
NEURAL = ("cnn", "bilstm", "transformer", "hybrid", "hybrid_classical")
MODELS = (*LINEAR, *NEURAL)
_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")

Params = Mapping[str, Any]


# ---------------------------------------------------------------- scores


def brier(probabilities: np.ndarray, labels: np.ndarray) -> float:
    """Multi-class Brier score: the mean over sentences of the summed squared error."""
    onehot = np.eye(N_CLASSES)[labels]
    return float(np.mean(np.sum((probabilities - onehot) ** 2, axis=1)))


def scores(probabilities: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Brier (the loss), log loss, accuracy, macro F1, MCC and each class's recall."""
    from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, recall_score

    chosen = probabilities.argmax(axis=1)
    clipped = np.clip(probabilities[np.arange(len(labels)), labels], 1e-12, 1.0)
    out = {
        "brier": brier(probabilities, labels),
        "log_loss": float(-np.mean(np.log(clipped))),
        "accuracy": float(accuracy_score(labels, chosen)),
        "macro_f1": float(f1_score(labels, chosen, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(labels, chosen)),
    }
    recalls = recall_score(labels, chosen, labels=range(N_CLASSES), average=None, zero_division=0)
    for name, value in zip(CLASSES, recalls, strict=True):
        out[f"recall_{name}"] = float(value)
    return out


# ---------------------------------------------------------------- inputs


def tokens(sentence: str) -> list[str]:
    return _TOKEN.findall(sentence.lower())


@dataclass(frozen=True)
class Vocabulary:
    index: Mapping[str, int]
    """Word -> id; 0 is padding, 1 an unknown word."""

    @classmethod
    def fit(cls, sentences: Sequence[str], min_count: int = MIN_COUNT) -> Vocabulary:
        counts = Counter(t for s in sentences for t in tokens(s))
        kept = sorted(w for w, c in counts.items() if c >= min_count)
        return cls({w: i + 2 for i, w in enumerate(kept)})

    def __len__(self) -> int:
        return len(self.index) + 2

    def encode(self, sentences: Sequence[str], length: int = MAX_TOKENS) -> torch.Tensor:
        out = torch.zeros(len(sentences), length, dtype=torch.long)
        for i, sentence in enumerate(sentences):
            ids = [self.index.get(t, 1) for t in tokens(sentence)][:length] or [1]
            out[i, : len(ids)] = torch.tensor(ids)
        return out


def _lexicon_scaled(panel: TextPanel) -> np.ndarray:
    """The lexicon shares standardised with the training part's mean and spread."""
    train = panel.lexicon[panel.train]
    spread = train.std(axis=0)
    out: np.ndarray = (panel.lexicon - train.mean(axis=0)) / np.where(spread > 0, spread, 1.0)
    return out


# ---------------------------------------------------------------- spaces


def space(trial: Any, name: str) -> dict[str, Any]:
    """One draw of a model's settings (`trial` is an Optuna trial)."""
    p: dict[str, Any] = {}
    if name in LINEAR:
        p["ngram_max"] = trial.suggest_int("ngram_max", 1, 2)
        p["min_df"] = trial.suggest_int("min_df", 1, 5)
        p["sublinear_tf"] = trial.suggest_categorical("sublinear_tf", [True, False])
    if name in ("tfidf_logistic", "tfidf_svm"):
        p["c"] = trial.suggest_float("c", 1e-2, 1e2, log=True)
    if name == "tfidf_boosting":
        p["learning_rate"] = trial.suggest_float("learning_rate", 0.01, 0.3, log=True)
        p["leaves"] = trial.suggest_int("leaves", 4, 64, log=True)
        p["rounds"] = trial.suggest_int("rounds", 50, 600, log=True)
        p["min_leaf"] = trial.suggest_int("min_leaf", 5, 50, log=True)
        p["colsample"] = trial.suggest_float("colsample", 0.3, 1.0)
    if name in NEURAL:
        p["embedding"] = trial.suggest_categorical("embedding", [32, 64, 128])
        p["dropout"] = trial.suggest_float("dropout", 0.0, 0.5)
        p["learning_rate"] = trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True)
        p["weight_decay"] = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
        p["batch"] = trial.suggest_categorical("batch", [32, 64, 128])
    if name in ("cnn", "hybrid", "hybrid_classical"):
        p["filters"] = trial.suggest_categorical("filters", [32, 64, 128])
    if name == "bilstm":
        p["hidden"] = trial.suggest_categorical("hidden", [32, 64, 128])
    if name == "transformer":
        p["layers"] = trial.suggest_int("layers", 1, 3)
        p["heads"] = trial.suggest_categorical("heads", [2, 4])
    if name in ("hybrid", "hybrid_classical"):
        p["n_qubits"] = trial.suggest_int("n_qubits", 2, 6)
        p["q_layers"] = trial.suggest_int("q_layers", 1, 4)
    return p


# ---------------------------------------------------------------- TF-IDF models


@dataclass
class Fitted:
    predict: Callable[[np.ndarray], np.ndarray]
    """Rows of the panel -> (rows, classes) probabilities."""
    validation_loss: float
    record: dict[str, Any] = field(default_factory=dict)


def _linear(panel: TextPanel, name: str, p: Params, seed: int, lexicon: bool) -> Fitted:
    from scipy import sparse
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC

    vectorizer = TfidfVectorizer(
        tokenizer=tokens,
        token_pattern=None,
        lowercase=False,
        ngram_range=(1, int(p["ngram_max"])),
        min_df=int(p["min_df"]),
        sublinear_tf=bool(p["sublinear_tf"]),
    )
    sentences = list(panel.sentences)
    vectorizer.fit([sentences[i] for i in panel.train])
    extra = _lexicon_scaled(panel) if lexicon else None

    def features(rows: np.ndarray) -> Any:
        words = vectorizer.transform([sentences[i] for i in rows])
        if extra is None:
            return words
        return sparse.hstack([words, sparse.csr_matrix(extra[rows])], format="csr")

    x, y = features(panel.train), panel.labels[panel.train]
    model: Any
    if name == "tfidf_logistic":
        model = LogisticRegression(C=float(p["c"]), max_iter=2000, random_state=seed)
    elif name == "tfidf_svm":
        model = CalibratedClassifierCV(
            LinearSVC(C=float(p["c"]), max_iter=20_000, random_state=seed), method="sigmoid", cv=3
        )
    else:
        import lightgbm

        model = lightgbm.LGBMClassifier(
            n_estimators=int(p["rounds"]),
            learning_rate=float(p["learning_rate"]),
            num_leaves=int(p["leaves"]),
            min_child_samples=int(p["min_leaf"]),
            colsample_bytree=float(p["colsample"]),
            random_state=seed,
            n_jobs=1,
            verbosity=-1,
        )
        x = x.astype(np.float32)
    model.fit(x, y)

    def predict(rows: np.ndarray) -> np.ndarray:
        found = features(rows)
        if name == "tfidf_boosting":
            found = found.astype(np.float32)
        out: np.ndarray = np.asarray(model.predict_proba(found), dtype=float)
        return out

    loss = brier(predict(panel.validation), panel.labels[panel.validation])
    return Fitted(predict, loss)


# ---------------------------------------------------------------- networks


class Encoder(nn.Module):
    """Token ids -> one vector per sentence (`size` numbers)."""

    size: int

    def __init__(self, kind: str, vocabulary: int, p: Params) -> None:
        super().__init__()
        self.kind = kind
        width = int(p["embedding"])
        self.embed = nn.Embedding(vocabulary, width, padding_idx=0)
        self.drop = nn.Dropout(float(p["dropout"]))
        if kind == "cnn":
            filters = int(p["filters"])
            self.convs = nn.ModuleList(
                nn.Conv1d(width, filters, k, padding=k // 2) for k in (3, 4, 5)
            )
            self.size = 3 * filters
        elif kind == "bilstm":
            hidden = int(p["hidden"])
            self.lstm = nn.LSTM(width, hidden, batch_first=True, bidirectional=True)
            self.size = 4 * hidden
        else:
            heads = int(p["heads"])
            width = width - width % heads
            self.project = nn.Linear(int(p["embedding"]), width)
            self.position = nn.Parameter(torch.zeros(MAX_TOKENS, width))
            layer = nn.TransformerEncoderLayer(
                width, heads, 2 * width, float(p["dropout"]), batch_first=True
            )
            self.transformer = nn.TransformerEncoder(
                layer, int(p["layers"]), enable_nested_tensor=False
            )
            self.size = width

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        mask = ids != 0
        x = self.drop(self.embed(ids))
        if self.kind == "cnn":
            x = x.transpose(1, 2)
            maxima = [
                torch.relu(conv(x))[:, :, : ids.shape[1]]
                .masked_fill(~mask[:, None, :], -1e4)
                .amax(dim=2)
                for conv in self.convs
            ]
            return torch.cat(maxima, dim=1)
        if self.kind == "bilstm":
            out, _ = self.lstm(x)
            weights = mask.unsqueeze(-1).to(out.dtype)
            mean = (out * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
            top = out.masked_fill(~mask.unsqueeze(-1), -1e4).amax(dim=1)
            return torch.cat([mean, top], dim=1)
        x = self.project(x) + self.position[: ids.shape[1]]
        out = self.transformer(x, src_key_padding_mask=~mask)
        weights = mask.unsqueeze(-1).to(out.dtype)
        pooled: torch.Tensor = (out * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
        return pooled


class TextNetwork(nn.Module):
    """Encoder, optionally the hybrid's bottleneck and circuit (or its classical control), then a
    linear head on the features and the lexicon shares."""

    def __init__(self, name: str, vocabulary: int, p: Params, extra: int) -> None:
        super().__init__()
        self.name = name
        kind = "cnn" if name.startswith("hybrid") else name
        self.encoder = Encoder(kind, vocabulary, p)
        width = self.encoder.size
        if name.startswith("hybrid"):
            n_qubits, q_layers = int(p["n_qubits"]), int(p["q_layers"])
            self.norm = nn.LayerNorm(width)
            self.bottleneck = nn.Linear(width, n_qubits)
            if name == "hybrid":
                self.weights = nn.Parameter(torch.rand(q_layers, n_qubits, 3) * 2.0 * math.pi)
            else:
                self.substitute = _substitute(n_qubits, 3 * q_layers * n_qubits)
            width = n_qubits
        self.head = nn.Linear(width + extra, N_CLASSES)

    def forward(self, ids: torch.Tensor, extra: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(ids)
        if self.name.startswith("hybrid"):
            squeezed = torch.tanh(self.bottleneck(self.norm(hidden)))
            if self.name == "hybrid":
                hidden = circuit(squeezed * (math.pi / 2), self.weights)
            else:
                hidden = self.substitute(squeezed)
        logits: torch.Tensor = self.head(torch.cat([hidden, extra], dim=1))
        return logits


def circuit_parameters(model: TextNetwork) -> int:
    """Parameters between the bottleneck and the head (the circuit, or its classical control)."""
    part = model.weights if model.name == "hybrid" else None
    if part is not None:
        return int(part.numel())
    return sum(int(q.numel()) for q in model.substitute.parameters())


def _neural(
    panel: TextPanel,
    name: str,
    p: Params,
    seed: int,
    lexicon: bool,
    max_epochs: int = MAX_EPOCHS,
    patience: int = PATIENCE,
) -> Fitted:
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    sentences = list(panel.sentences)
    vocabulary = Vocabulary.fit([sentences[i] for i in panel.train])
    ids = vocabulary.encode(sentences)
    extra_np = _lexicon_scaled(panel) if lexicon else np.zeros((len(sentences), 0))
    extra = torch.tensor(extra_np, dtype=torch.float32)
    labels = torch.tensor(panel.labels, dtype=torch.long)
    model = TextNetwork(name, len(vocabulary), p, extra.shape[1])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(p["learning_rate"]), weight_decay=float(p["weight_decay"])
    )
    train = torch.tensor(panel.train)
    batch = int(p["batch"])

    def predict(rows: np.ndarray) -> np.ndarray:
        model.eval()
        with torch.no_grad():
            index = torch.tensor(rows)
            out = torch.softmax(model(ids[index], extra[index]), dim=1)
        result: np.ndarray = out.numpy().astype(float)
        return result

    best, best_state, best_epoch, waited, epoch = math.inf, None, 0, 0, 0
    start = time.perf_counter()
    stop = "epoch_limit"
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = train[torch.randperm(len(train), generator=generator)]
        for chunk in torch.split(order, batch):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(ids[chunk], extra[chunk]), labels[chunk])
            if not torch.isfinite(loss):
                stop = "diverged"
                break
            loss.backward()  # type: ignore[no-untyped-call]
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        if stop == "diverged":
            break
        current = brier(predict(panel.validation), panel.labels[panel.validation])
        if current < best - 1e-9:
            best, best_epoch, waited = current, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= patience:
                stop = "patience"
                break
    if best_state is None:
        return Fitted(predict, math.inf, {"stop": stop, "epochs": epoch})
    model.load_state_dict(best_state)
    record = {
        "best_epoch": best_epoch,
        "epochs": epoch,
        "stop": stop,
        "seconds": time.perf_counter() - start,
        "parameters": sum(int(q.numel()) for q in model.parameters()),
    }
    if name.startswith("hybrid"):
        record["circuit_parameters"] = circuit_parameters(model)
    return Fitted(predict, best, record)


def fit(
    panel: TextPanel,
    name: str,
    p: Params,
    seed: int,
    *,
    lexicon: bool = True,
    max_epochs: int = MAX_EPOCHS,
    patience: int = PATIENCE,
) -> Fitted:
    if name in LINEAR:
        return _linear(panel, name, p, seed, lexicon)
    if name in NEURAL:
        return _neural(panel, name, p, seed, lexicon, max_epochs, patience)
    raise ValueError(f"unknown text model {name!r}")


# ---------------------------------------------------------------- search


@dataclass
class Search:
    name: str
    lexicon: bool
    best: dict[str, Any]
    validation_loss: float
    trials: list[dict[str, Any]]
    refits: list[dict[str, Any]]
    """Per seed: the validation loss and scores (no test prediction)."""


def search(
    panel: TextPanel,
    name: str,
    *,
    lexicon: bool = True,
    trials: int = TRIALS,
    random_trials: int = TRIALS_RANDOM,
    seeds: Sequence[int] = SEEDS,
    max_epochs: int = MAX_EPOCHS,
    patience: int = PATIENCE,
) -> Search:
    """TPE search on the validation Brier score with seed 0, then the refit seeds."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    history: list[dict[str, Any]] = []

    def objective(trial: Any) -> float:
        params = space(trial, name)
        found = fit(
            panel, name, params, 0, lexicon=lexicon, max_epochs=max_epochs, patience=patience
        )
        history.append(
            {
                "number": trial.number,
                "params": params,
                "validation_loss": found.validation_loss,
                **found.record,
            }
        )
        return found.validation_loss

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=SAMPLER_SEED, n_startup_trials=random_trials),
    )
    study.optimize(objective, n_trials=trials)
    finite = [h for h in history if math.isfinite(h["validation_loss"])]
    if not finite:
        raise ValueError(f"T15/{name}: every trial failed")
    best = min(finite, key=lambda h: h["validation_loss"])
    stochastic = name in NEURAL or name == "tfidf_boosting"
    refits = []
    for seed in seeds if stochastic else seeds[:1]:
        found = fit(
            panel,
            name,
            best["params"],
            seed,
            lexicon=lexicon,
            max_epochs=max_epochs,
            patience=patience,
        )
        validation = found.predict(panel.validation)
        refits.append(
            {"seed": seed, **scores(validation, panel.labels[panel.validation]), **found.record}
        )
    return Search(
        name=name,
        lexicon=lexicon,
        best=dict(best["params"]),
        validation_loss=float(np.mean([r["brier"] for r in refits])),
        trials=history,
        refits=refits,
    )


def basic_scores(panel: TextPanel) -> dict[str, dict[str, float]]:
    """The basic rules' validation scores."""
    rows = panel.validation
    return {k: scores(v[rows], panel.labels[rows]) for k, v in panel.basic.items()}
