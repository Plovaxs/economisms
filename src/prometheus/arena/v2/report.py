"""From the predictions on disk to every number of the study: losses, measures, comparisons, costs.

`python -m prometheus.arena.v2 report` reads the selection files, the champions file and the
evaluation files, and writes `docs/arena_v2/results/` and `docs/arena_v2/tables/`.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from prometheus.arena.v2 import measures, models, problems, statistics, study
from prometheus.arena.v2.networks import ABLATIONS

VOLATILITY = ("n2_volatility", "e_volatility")
RETURNS = ("n3_return", "e_market_return")
RESULT_FILES = {
    "basic": "classical_results.json",
    "econometric": "classical_results.json",
    "ml": "classical_results.json",
    "deep": "deep_learning_results.json",
    "hybrid": "hybrid_results.json",
    "quantum": "quantum_results.json",
    "compressed": "quantum_results.json",
}


@dataclass
class Entry:
    """One model (or ablation arm) on one problem: a forecast a seed."""

    test: np.ndarray
    """(seeds, test samples), in the target's units or probabilities."""
    validation: np.ndarray
    sigma: np.ndarray | None
    info: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class Loaded:
    problem: problems.Problem
    data: problems.Scaled
    entries: dict[str, dict[str, Entry]]
    """model (or model:ablation) -> track -> entry."""
    champions: dict[str, Any]

    def monthly(self, key: str, track: str = "B") -> np.ndarray:
        """The model's loss in each test month, averaged over seeds."""
        entry = self.entry(key, track)
        rows = self.problem.test
        per_seed = [
            measures.monthly(self.problem, rows, measures.losses(self.problem, self.data, rows, f))[
                1
            ]
            for f in entry.test
        ]
        result: np.ndarray = np.mean(per_seed, axis=0)
        return result

    def entry(self, key: str, track: str = "B") -> Entry:
        tracks = self.entries[key]
        return tracks.get(track, tracks["B"])


def load(name: str, work: Path = study.WORK) -> Loaded:
    problem = problems.build(name)
    data = problems.scaled(problem)
    champions = json.loads(study.CHAMPIONS.read_text(encoding="utf-8"))[name]
    collected: dict[tuple[str, str], dict[str, list[tuple[int, Any]]]] = {}
    for path in sorted((work / "evaluation").glob(f"{name}__*.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        with np.load(path.with_suffix(".npz")) as arrays:
            for label, info in report["runs"].items():
                model, track, seed = label.split("|")
                bucket = collected.setdefault(
                    (model, track), {"test": [], "validation": [], "sigma": [], "info": []}
                )
                number = int(seed)
                bucket["test"].append((number, arrays[f"test|{label}"]))
                bucket["validation"].append((number, arrays[f"validation|{label}"]))
                if f"sigma|{label}" in arrays:
                    bucket["sigma"].append((number, arrays[f"sigma|{label}"]))
                bucket["info"].append(
                    (number, info | {"peak_memory_mb": report.get("peak_memory_mb")})
                )
    entries: dict[str, dict[str, Entry]] = {}
    for (model, track), bucket in collected.items():
        ordered = {k: [v for _, v in sorted(bucket[k], key=lambda x: x[0])] for k in bucket}
        entries.setdefault(model, {})[track] = Entry(
            test=np.stack(ordered["test"]),
            validation=np.stack(ordered["validation"]),
            sigma=np.stack(ordered["sigma"]) if ordered["sigma"] else None,
            info=ordered["info"],
        )
    expected = set(champions["validation_losses"])
    missing = expected - set(entries)
    if missing:
        raise ValueError(f"{name}: no predictions for {sorted(missing)}")
    return Loaded(problem, data, entries, champions)


def normal_crps(y: np.ndarray, mean: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    z = (y - mean) / sigma
    result: np.ndarray = sigma * (
        z * (2.0 * stats.norm.cdf(z) - 1.0) + 2.0 * stats.norm.pdf(z) - 1.0 / math.sqrt(math.pi)
    )
    return result


def _residual_spread(problem: problems.Problem, forecast: np.ndarray) -> np.ndarray:
    """Per series, the standard deviation of the validation errors; one a test sample."""
    rows = problem.validation
    errors = problem.target[rows] - forecast
    spread = np.array(
        [errors[problem.series[rows] == s].std() for s in range(len(problem.series_names))]
    )
    result: np.ndarray = np.maximum(spread, 1e-12)[problem.series[problem.test]]
    return result


def _persistence_error(problem: problems.Problem) -> np.ndarray:
    """Per series, the mean absolute change over the training samples (the MASE denominator)."""
    rows = problem.train
    change = np.abs(problem.target[rows] - problem.basic["persistence"][rows])
    return np.array(
        [change[problem.series[rows] == s].mean() for s in range(len(problem.series_names))]
    )


def baseline_of(loaded: Loaded) -> str:
    """The basic rule with the lowest validation loss: the reference for skill."""
    table = loaded.champions["validation_losses"]
    return min(loaded.problem.basic, key=lambda rule: table[rule])


def measure(loaded: Loaded, key: str, track: str = "B") -> dict[str, Any]:
    """Every measure of one model on the test samples, averaged over its seeds."""
    problem, data = loaded.problem, loaded.data
    entry = loaded.entry(key, track)
    rows = problem.test
    y, scale = problem.target[rows], data.scale[rows]
    loss = loaded.monthly(key, track)
    seed_losses = [measures.score(problem, data, rows, f) for f in entry.test]
    baseline = loaded.monthly(baseline_of(loaded))
    out: dict[str, Any] = {
        "validation_loss": float(
            np.mean(
                [measures.score(problem, data, problem.validation, f) for f in entry.validation]
            )
        ),
        "test_loss": float(loss.mean()),
        "seed_losses": seed_losses,
        "seed_loss_sd": float(np.std(seed_losses)),
        "ensemble_loss": measures.score(problem, data, rows, entry.test.mean(axis=0)),
        "skill_vs_basic": float(1.0 - loss.mean() / baseline.mean()),
        "basic_rule": baseline_of(loaded),
        "per_series_loss": {
            series: float(
                np.mean(
                    [
                        measures.losses(problem, data, rows, f)[problem.series[rows] == s].mean()
                        for f in entry.test
                    ]
                )
            )
            for s, series in enumerate(problem.series_names)
        },
    }
    if problem.kind == "classification":
        return out
    errors = y[None, :] - entry.test
    out |= {
        "mse": float(np.mean(errors**2)),
        "rmse": float(np.mean(np.sqrt((errors**2).mean(axis=1)))),
        "mae": float(np.mean(np.abs(errors))),
        "bias": float(np.mean(-errors)),
        "mase": float(np.mean(np.abs(errors) / _persistence_error(problem)[problem.series[rows]])),
        "r2_oos": float(
            1.0
            - np.mean((errors / scale) ** 2)
            / np.mean(((y - problem.basic["expanding_mean"][rows]) / scale) ** 2)
        ),
    }
    if problem.name in RETURNS:
        out["directional_accuracy"] = float(np.mean((entry.test > 0) == (y > 0)[None, :]))
        out["share_of_positive_months"] = float(np.mean(y > 0))
    crps, coverage, qlike = [], [], []
    for seed, forecast in enumerate(entry.test):
        spread = _residual_spread(problem, entry.validation[seed])
        sigma = entry.sigma[seed] if entry.sigma is not None else spread
        crps.append(float(np.mean(normal_crps(y, forecast, sigma) / scale)))
        coverage.append(float(np.mean(np.abs(y - forecast) <= 1.6448536269514722 * sigma)))
        if problem.name in VOLATILITY:
            # the variance forecast of a log-volatility forecast, lognormal mean correction
            ratio = np.exp(2.0 * (y - forecast) - 2.0 * spread**2)
            qlike.append(float(np.mean(ratio - np.log(ratio) - 1.0)))
    out["crps_scaled"] = float(np.mean(crps))
    out["coverage90"] = float(np.mean(coverage))
    if qlike:
        out["qlike"] = float(np.mean(qlike))
    return out


def best_threshold(probability: np.ndarray, label: np.ndarray) -> float:
    """The cut with the highest F1 on these samples."""
    values = np.unique(probability)
    cuts = np.concatenate([[0.5], (values[1:] + values[:-1]) / 2.0])

    def f1(cut: float) -> float:
        called = probability >= cut
        hits = float(np.sum(called & (label == 1)))
        return 2.0 * hits / max(float(called.sum() + (label == 1).sum()), 1.0)

    return float(max(cuts, key=f1))


def confusion_measures(label: np.ndarray, called: np.ndarray) -> dict[str, float]:
    tp = float(np.sum(called & (label == 1)))
    fp = float(np.sum(called & (label == 0)))
    fn = float(np.sum(~called & (label == 1)))
    tn = float(np.sum(~called & (label == 0)))

    def ratio(a: float, b: float) -> float:
        return a / b if b else 0.0

    precision, recall = ratio(tp, tp + fp), ratio(tp, tp + fn)
    specificity, negative = ratio(tn, tn + fp), ratio(tn, tn + fn)
    f1 = ratio(2 * tp, 2 * tp + fp + fn)
    other = ratio(2 * tn, 2 * tn + fn + fp)
    under = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "accuracy": ratio(tp + tn, tp + tn + fp + fn),
        "balanced_accuracy": (recall + specificity) / 2.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "macro_f1": (f1 + other) / 2.0,
        "negative_predictive_value": negative,
        "mcc": (tp * tn - fp * fn) / under if under else 0.0,
        "true_positives": tp,
        "false_alarms": fp,
        "misses": fn,
        "true_negatives": tn,
    }


def classification(loaded: Loaded, key: str, track: str = "B") -> dict[str, Any]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    problem = loaded.problem
    entry = loaded.entry(key, track)
    label_validation = problem.target[problem.validation].astype(int)
    label = problem.target[problem.test].astype(int)
    per_seed: list[dict[str, Any]] = []
    for validation, test in zip(entry.validation, entry.test, strict=True):
        cut = best_threshold(validation, label_validation)
        clipped = np.clip(test, 1e-6, 1.0 - 1e-6)
        per_seed.append(
            {
                "threshold": cut,
                "brier": float(np.mean((test - label) ** 2)),
                "log_loss": float(
                    -np.mean(label * np.log(clipped) + (1 - label) * np.log(1 - clipped))
                ),
                "roc_auc": float(roc_auc_score(label, test)),
                "pr_auc": float(average_precision_score(label, test)),
                **{
                    f"at_threshold.{k}": v
                    for k, v in confusion_measures(label, test >= cut).items()
                },
                **{f"at_half.{k}": v for k, v in confusion_measures(label, test >= 0.5).items()},
            }
        )
    out: dict[str, Any] = {k: float(np.mean([s[k] for s in per_seed])) for k in per_seed[0]}
    ensemble = entry.test.mean(axis=0)
    cut = best_threshold(entry.validation.mean(axis=0), label_validation)
    out["ensemble"] = {"threshold": cut, **confusion_measures(label, ensemble >= cut)}
    edges = np.linspace(0.0, 1.0, 11)
    bins = np.clip(np.digitize(ensemble, edges) - 1, 0, 9)
    out["calibration"] = [
        {
            "forecast": float(ensemble[bins == b].mean()),
            "observed": float(label[bins == b].mean()),
            "count": int(np.sum(bins == b)),
        }
        for b in range(10)
        if np.any(bins == b)
    ]
    return out


def comparisons(loaded: Loaded) -> dict[str, Any]:
    """Every model against C; D against C and H against K at other block lengths; the MCS."""
    chosen = loaded.champions
    c, d, h, k = chosen["C"], chosen["D"], chosen["H"], chosen["K"]
    reference = loaded.monthly(c)
    keys = [key for key in loaded.entries if ":" not in key]
    out: dict[str, Any] = {
        "C": c,
        "D": d,
        "H": h,
        "K": k,
        "every_model_against_C": statistics.family_of_comparisons(
            [(key, loaded.monthly(key), reference) for key in keys if key != c]
        ),
        "model_confidence_set": statistics.confidence_set(
            {key: loaded.monthly(key) for key in keys}
        ),
        "block_lengths": {
            str(block): {
                "D_against_C": statistics.compare(loaded.monthly(d), reference, block=block),
                "H_against_K": statistics.compare(
                    loaded.monthly(h), loaded.monthly(k), block=block
                ),
            }
            for block in (6, 12, 24)
        },
        "track_A": {
            "D_against_C": statistics.compare(loaded.monthly(d, "A"), loaded.monthly(c, "A")),
            "H_against_K": statistics.compare(loaded.monthly(h, "A"), loaded.monthly(k, "A")),
        },
    }
    return out


HYPOTHESES = (
    ("H1", "n1_inflation", "D", "C", "the best deep model is not better than the best classical"),
    ("H2", "n2_volatility", "D", "C", "the best deep model is not better than the best classical"),
    ("H3", "n3_return", "D", "C", "the best deep model is not better than the best classical"),
    ("H4", "n1_inflation", "H", "K", "the circuit does not help"),
    ("H5", "n2_volatility", "H", "K", "the circuit does not help"),
    ("H6", "n3_return", "H", "K", "the circuit does not help"),
)


def hypotheses(loaded: Mapping[str, Loaded]) -> dict[str, Any]:
    """The six pre-specified comparisons, Holm-corrected together."""
    pairs = []
    for name, problem, a, b, _ in HYPOTHESES:
        chosen = loaded[problem].champions
        pairs.append((name, loaded[problem].monthly(chosen[a]), loaded[problem].monthly(chosen[b])))
    results = statistics.family_of_comparisons(pairs)
    for name, problem, a, b, expectation in HYPOTHESES:
        chosen = loaded[problem].champions
        results[name] |= {
            "problem": problem,
            "model": chosen[a],
            "against": chosen[b],
            "written_expectation": expectation,
            "test_months": len(loaded[problem].monthly(chosen[a])),
        }
    return results


def ablations(loaded: Loaded) -> dict[str, Any]:
    """The trainable circuit against each thing put in its place, Holm over the problem."""
    hybrids = [key for key in loaded.entries if key.startswith("hybrid_") and ":" not in key]
    pairs = [
        (
            f"{hybrid}:{arm}",
            loaded.monthly(hybrid),
            loaded.monthly(f"{hybrid}:{arm}"),
        )
        for hybrid in hybrids
        for arm in ABLATIONS[1:]
    ]
    return {
        "losses": {
            hybrid: {
                arm: float(
                    loaded.monthly(hybrid if arm == "trainable" else f"{hybrid}:{arm}").mean()
                )
                for arm in ABLATIONS
            }
            for hybrid in hybrids
        },
        "circuit_minus_arm": statistics.family_of_comparisons(pairs),
    }


def circuit_only(loaded: Loaded) -> dict[str, Any]:
    """The circuit-only models against classical ones on the same four components and on all
    inputs."""
    pairs = [
        (f"{quantum} against {other}", loaded.monthly(quantum), loaded.monthly(other))
        for quantum in models.QUANTUM
        for other in (*models.COMPRESSED, "ridge", "xgboost", "mlp")
    ]
    return statistics.family_of_comparisons(pairs)


def costs(loaded: Loaded) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, tracks in loaded.entries.items():
        info = tracks["B"].info
        row: dict[str, Any] = {
            "family": models.family(key.split(":")[0]),
            "parameters": info[0].get("parameters"),
            "fit_seconds": float(np.mean([i.get("fit_seconds", 0.0) for i in info])),
            "inference_microseconds_per_sample": 1e6
            * float(np.median([i["inference_seconds_per_sample"] for i in info])),
            "peak_memory_mb": info[0].get("peak_memory_mb"),
        }
        if "epochs" in info[0]:
            row["epochs"] = float(np.mean([i["epochs"] for i in info]))
            row["best_epoch"] = float(np.mean([i["best_epoch"] for i in info]))
        path = study.selection_path(loaded.problem.name, key)
        if ":" not in key and path.is_file():
            selection = json.loads(path.read_text(encoding="utf-8"))
            row["search_seconds"] = selection["seconds"]
            if "trials" in selection:
                row["trials"] = len(selection["trials"])
                row["failed_trials"] = sum("error" in t for t in selection["trials"])
        out[key] = row
    return out


def save_predictions(loaded: Loaded, directory: Path) -> None:
    problem = loaded.problem
    arrays: dict[str, np.ndarray] = {
        "target": problem.target[problem.test],
        "month": problem.target_month[problem.test].astype(str),
        "series": np.array(problem.series_names)[problem.series[problem.test]],
        "scale": loaded.data.scale[problem.test],
    }
    for key, tracks in loaded.entries.items():
        arrays[f"{key}|B"] = tracks["B"].test.astype(np.float32)
        if "A" in tracks:
            arrays[f"{key}|A"] = tracks["A"].test.astype(np.float32)
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory / f"{problem.name}.npz", **arrays)  # type: ignore[arg-type]


def build(output: Path = study.OUTPUT, work: Path = study.WORK) -> None:
    results = output / "results"
    everything = {name: load(name, work) for name in (*problems.PANELS, *problems.EXPLORATORY)}
    files: dict[str, dict[str, Any]] = {name: {} for name in set(RESULT_FILES.values())}
    compared: dict[str, Any] = {"hypotheses": hypotheses(everything), "problems": {}}
    ablated: dict[str, Any] = {}
    cost: dict[str, Any] = {}
    for name, loaded in everything.items():
        track = loaded.problem.track
        for key in loaded.entries:
            base = key.split(":")[0]
            target = files[RESULT_FILES[models.family(base)]]
            entry = measure(loaded, key)
            if "A" in loaded.entries[key]:
                entry["track_A"] = measure(loaded, key, "A")
            target.setdefault(name, {"evidence": _evidence(track), "models": {}})["models"][key] = (
                entry
            )
        compared["problems"][name] = {"evidence": _evidence(track), **comparisons(loaded)}
        ablated[name] = {
            "evidence": _evidence(track),
            "hybrid": ablations(loaded),
            "circuit_only": circuit_only(loaded),
        }
        cost[name] = costs(loaded)
        save_predictions(loaded, results / "predictions")
    recession = everything["e_recession"]
    labels = recession.problem.target
    scores = {
        "evidence": _evidence("E"),
        "prevalence": {
            part: float(labels[rows].mean())
            for part, rows in (
                ("train", recession.problem.train),
                ("validation", recession.problem.validation),
                ("test", recession.problem.test),
            )
        },
        "test_samples": len(recession.problem.test),
        "models": {key: classification(recession, key) for key in recession.entries},
    }
    for filename, content in files.items():
        study._write(results / filename, content)
    study._write(results / "statistical_comparisons.json", compared)
    study._write(results / "ablation_results.json", ablated)
    study._write(results / "classification_metrics.json", scores)
    study._write(results / "computational_costs.json", cost)


def _evidence(track: str) -> str:
    return "pre-specified" if track == "N" else "exploratory: these test periods had been seen"
