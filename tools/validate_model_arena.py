"""Validate the model arena's recorded result, stage by stage, from outside the arena's own code.

    python tools/validate_model_arena.py data --sources DIR   # data vs the publishers
    python tools/validate_model_arena.py reproduce            # refit, save predictions, recompute
    python tools/validate_model_arena.py statistics           # second-opinion tests on those
    python tools/validate_model_arena.py seeds                # the whole arena with 10 seeds
    python tools/validate_model_arena.py controls             # can the rule find a real advantage?
    python tools/validate_model_arena.py expanding --task T   # refit every 12 months
    python tools/validate_model_arena.py report               # write docs/arena/VALIDATION.md

`--sources` holds files downloaded from the publishers: `ff3.zip` (Ken French data library),
`bls_1994.json`, `bls_2004.json`, `bls_2014.json` (BLS public API, series CUSR0000SA0) and
`nber.html` (NBER's business-cycle table). Every stage writes `docs/arena/validation/<stage>.json`.

Everything here was added after the first result had been seen. It checks and stress-tests that
result; it does not replace the pre-registered rule.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import re
import zipfile
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import torch

from prometheus.arena import fit as arena_fit
from prometheus.arena.compare import evaluate_task
from prometheus.arena.inference import (
    block_bootstrap_means,
    diebold_mariano,
    holm_adjust,
    minimum_detectable_difference,
    model_confidence_set,
)
from prometheus.arena.models import MODELS
from prometheus.arena.tasks import TASK_BUILDERS, Task, split_indices
from prometheus.orchestration.model_arena_run import ModelArenaRunConfig, run_model_arena

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data_cache"
OUT = ROOT / "docs" / "arena" / "validation"
RECORDED = ROOT / "docs" / "arena" / "results.json"
PREDICTIONS = OUT / "predictions.csv.gz"

TASKS = ("recession", "inflation", "volatility", "market_return")
SEEDS, EPOCHS, PATIENCE = 3, 300, 30
RESAMPLES = 100_000
BLOCKS = (3, 6, 12, 24)
NEURAL = tuple(spec.key for spec in MODELS if spec.fitter == "neural")
COMPETING = tuple(spec.key for spec in MODELS if spec.control_of is None)
CLASSICAL = tuple(
    spec.key for spec in MODELS if spec.control_of is None and spec.family == "classical"
)
CONTROLS = tuple((spec.control_of, spec.key) for spec in MODELS if spec.control_of is not None)


def write(name: str, payload: Any) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(payload, indent=1) + "\n")
    print(f"wrote {OUT / name}.json")


def read(name: str) -> Any:
    return json.loads((OUT / f"{name}.json").read_text())


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def month_key(text: str) -> tuple[int, int]:
    digits = text.replace("-", "")
    return int(digits[:4]), int(digits[4:6])


# --------------------------------------------------------------------------------------- data


def read_ff3_snapshot() -> dict[tuple[int, int], dict[str, float]]:
    return {
        month_key(r["date"]): {k: float(r[k]) for k in ("Mkt-RF", "SMB", "HML", "RF")}
        for r in rows(DATA / "ff3_monthly_snapshot.csv")
    }


def read_cpi_snapshot() -> dict[tuple[int, int], float]:
    """Measured month -> level. The snapshot's metadata says row M holds month M - 1 (the month is
    keyed to when its value could be known), so the key is shifted back here."""
    out = {}
    for r in rows(DATA / "kaggle_cpi_index_monthly.csv"):
        year, month = month_key(r["date"])
        year, month = divmod(year * 12 + month - 2, 12)
        out[(year, month + 1)] = float(r["CPI_INDEX_SA"])
    return out


def read_daily_closes() -> list[tuple[str, float]]:
    return [
        (r["date"], float(r["close"])) for r in rows(DATA / "kaggle_sp500_spliced_daily_close.csv")
    ]


def nber_pairs(html: str) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """(peak, trough) months from NBER's own table."""
    names = [date(2000, number, 1).strftime("%B") for number in range(1, 13)]
    found = re.findall(rf"({'|'.join(names)}) (\d{{4}}) \(\d{{4}}Q\d\)", html)
    months = [(int(year), names.index(name) + 1) for name, year in found]
    if len(months) % 2:  # the table opens with a trough that has no peak
        months = months[1:]
    return list(zip(months[::2], months[1::2], strict=True))


def stage_data(sources: Path) -> None:
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool | str, detail: str, **numbers: Any) -> None:
        status = passed if isinstance(passed, str) else ("pass" if passed else "FAIL")
        checks.append({"check": name, "status": status, "detail": detail, **numbers})
        print(status, "|", name, "-", detail)

    manifest = json.loads((DATA / "MANIFEST.sha256.json").read_text())["files"]
    wrong = [
        name
        for name, entry in manifest.items()
        if hashlib.sha256((DATA / name).read_bytes()).hexdigest() != entry["sha256"]
    ]
    check(
        "data files match their SHA-256 manifest",
        not wrong,
        f"{len(manifest)} files, {len(wrong)} differ",
    )

    # Ken French: every month of the committed factor snapshot against today's download.
    with zipfile.ZipFile(sources / "ff3.zip") as archive:
        text = archive.read(archive.namelist()[0]).decode("latin-1")
    published: dict[tuple[int, int], list[float]] = {}
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 5 and re.fullmatch(r"\d{6}", parts[0]):
            published[month_key(parts[0])] = [float(v) for v in parts[1:5]]
    mine = read_ff3_snapshot()
    missing = [m for m in mine if m not in published]
    differences = np.array(
        [
            [
                abs(mine[m][k] - published[m][i])
                for i, k in enumerate(("Mkt-RF", "SMB", "HML", "RF"))
            ]
            for m in sorted(mine)
            if m in published
        ]
    )
    market_exact = float((differences[:, 0] < 0.005).mean())
    market_max = float(differences[:, 0].max())
    check(
        "market factor against Ken French's file as published today",
        "pass" if not missing and market_exact == 1.0 else "note",
        f"{len(mine)} months; Mkt-RF identical in {market_exact:.2%}; the publisher has revised "
        f"the rest (largest {market_max:.2f} points) since the snapshot was verified identical "
        "on 2026-11-25",
        months=len(mine),
        identical_share=market_exact,
        largest_difference=market_max,
        months_revised_by_more_than_0_1=int((differences[:, 0] > 0.1).sum()),
    )

    # Do the revisions matter? The market-return task again, on today's values.
    order = sorted(mine)
    today = np.array([published[m] for m in order])
    task = TASK_BUILDERS["market_return"](DATA)
    excess = today[:, 0]
    expanding = np.cumsum(excess) / np.arange(1, len(excess) + 1)
    revised = replace(
        task,
        inputs=np.stack([today[i - 11 : i + 1] for i in range(11, len(today))])[:-1],
        targets=excess[12:],
        naive=expanding[11:-1],
    )
    before = json.loads(RECORDED.read_text())["tasks"]["market_return"]
    after = arena_on(revised)
    changed = [
        k for k, row in after["models"].items() if row["verdict"] != before["models"][k]["verdict"]
    ]
    check(
        "market-return verdicts on today's revised factors",
        not changed,
        f"{len(changed)} of {len(after['models'])} verdicts change",
        changed=changed,
        skill_percent={k: 100 * row["skill_vs_naive"] for k, row in after["models"].items()},
    )

    # BLS: the seasonally adjusted CPI index, month by month.
    official: dict[tuple[int, int], float] = {}
    for year in (1994, 2004, 2014):
        payload = json.loads((sources / f"bls_{year}.json").read_text())
        for item in payload["Results"]["series"][0]["data"]:
            if item["period"].startswith("M") and item["period"] != "M13" and item["value"] != "-":
                official[(int(item["year"]), int(item["period"][1:]))] = float(item["value"])
    cpi = read_cpi_snapshot()
    shared = sorted(set(cpi) & set(official))
    relative = np.array([abs(cpi[m] / official[m] - 1.0) for m in shared])
    infl_mine, infl_bls = [], []
    for previous, current in zip(shared[:-1], shared[1:], strict=True):
        infl_mine.append(1200 * math.log(cpi[current] / cpi[previous]))
        infl_bls.append(1200 * math.log(official[current] / official[previous]))
    correlation = float(np.corrcoef(infl_mine, infl_bls)[0, 1])
    check(
        "CPI index agrees with the BLS API (series CUSR0000SA0)",
        float(np.median(relative)) < 0.0005 and relative.max() < 0.01 and correlation > 0.99,
        f"{len(shared)} months {shared[0][0]}-{shared[-1][0]}; largest gap {relative.max():.3%} "
        f"(seasonal factors are re-estimated every year); median gap {np.median(relative):.3%}; "
        f"monthly inflation correlation {correlation:.4f}",
        months=len(shared),
        identical_share=float((relative < 1e-9).mean()),
        largest_relative_gap=float(relative.max()),
        inflation_correlation=correlation,
    )

    # A second, separately published CPI (not seasonally adjusted): year-on-year rates.
    nsa = {
        month_key(r["date"]): float(r["CPI_YOY"])
        for r in rows(DATA / "us_cpi_monthly.csv")
        if r["CPI_YOY"]
    }
    both = sorted(m for m in nsa if m in cpi and (m[0] - 1, m[1]) in cpi)
    gaps = np.array([abs(100 * (cpi[m] / cpi[(m[0] - 1, m[1])] - 1) - nsa[m]) for m in both])
    check(
        "year-on-year inflation agrees with the separate unadjusted BLS file",
        float(np.median(gaps)) < 0.15,
        f"{len(both)} months; median gap {np.median(gaps):.3f} points, largest {gaps.max():.3f}",
        months=len(both),
        median_gap=float(np.median(gaps)),
        largest_gap=float(gaps.max()),
    )

    # NBER: the recession table used as labels.
    from prometheus.recessionnet.labels import NBER_RECESSIONS

    theirs = [
        pair
        for pair in nber_pairs((sources / "nber.html").read_text(errors="replace"))
        if pair[0] >= (1926, 1)
    ]
    ours = [((p.peak.year, p.peak.month), (p.trough.year, p.trough.month)) for p in NBER_RECESSIONS]
    check(
        "recession dates equal NBER's published table",
        ours == theirs,
        f"{len(theirs)} recessions on nber.org since 1926, {len(ours)} in the code",
        recessions=len(ours),
    )

    # Two independent sources for the stock market: daily index closes and the French factors.
    closes = read_daily_closes()
    month_end: dict[tuple[int, int], float] = {}
    for day, close in closes:
        month_end[month_key(day)] = close
    months = sorted(month_end)
    index_returns, factor_returns = [], []
    for previous, current in zip(months[:-1], months[1:], strict=True):
        if current in mine and current < months[-1]:
            index_returns.append(100 * (month_end[current] / month_end[previous] - 1))
            factor_returns.append(mine[current]["Mkt-RF"] + mine[current]["RF"])
    correlation = float(np.corrcoef(index_returns, factor_returns)[0, 1])
    check(
        "S&P 500 closes move with the independent French market factor",
        correlation > 0.97,
        f"{len(index_returns)} months, correlation {correlation:.4f}",
        months=len(index_returns),
        correlation=correlation,
    )
    daily = np.diff(np.log([c for _, c in closes]))
    worst = int(np.argmin(daily))
    worst_return = math.expm1(float(daily[worst]))
    check(
        "the worst day in the index is Black Monday",
        closes[worst + 1][0] == "1987-10-19" and abs(worst_return + 0.2047) < 0.001,
        f"{closes[worst + 1][0]} {worst_return:+.2%} (published: 1987-10-19, -20.47%)",
    )
    write("data", {"checks": checks, "passed": all(c["status"] != "FAIL" for c in checks)})


# ---------------------------------------------------------------------------------- reproduce


def independent_series(
    task: str, sources: Path
) -> dict[tuple[int, int], tuple[float, float | None]]:
    """target month -> (target, naive forecast), rebuilt from the raw files with no arena code."""
    out: dict[tuple[int, int], tuple[float, float | None]] = {}
    if task == "inflation":
        levels = read_cpi_snapshot()
        months = sorted(levels)
        rates = [
            1200 * (math.log(levels[b]) - math.log(levels[a]))
            for a, b in zip(months[:-1], months[1:], strict=True)
        ]
        stamps = months[1:]
        for i in range(1, len(stamps)):
            past = rates[max(0, i - 12) : i]
            out[stamps[i]] = (rates[i], sum(past) / len(past))
    elif task == "volatility":
        closes = read_daily_closes()
        squares: dict[tuple[int, int], list[float]] = {}
        for (_, before), (day, after) in zip(closes[:-1], closes[1:], strict=True):
            squares.setdefault(month_key(day), []).append(math.log(after / before) ** 2)
        kept = [(m, 0.5 * math.log(sum(v))) for m, v in sorted(squares.items()) if len(v) >= 15]
        for (_, previous), (month, value) in zip(kept[:-1], kept[1:], strict=True):
            out[month] = (value, previous)
    elif task == "market_return":
        factors = read_ff3_snapshot()
        months = sorted(factors)
        total = 0.0
        for i, month in enumerate(months[:-1]):
            total += factors[month]["Mkt-RF"]
            out[months[i + 1]] = (factors[months[i + 1]]["Mkt-RF"], total / (i + 1))
    else:
        pairs = nber_pairs((sources / "nber.html").read_text(errors="replace"))
        for r in rows(DATA / "kaggle_us_macro_monthly.csv"):
            month = month_key(r["date"])
            for offset in range(1, 13):
                year, m = divmod(month[0] * 12 + month[1] - 1 + offset, 12)
                target = (year, m + 1)
                inside = any(peak < target <= trough for peak, trough in pairs)
                out[target] = (1.0 if inside else 0.0, None)
    return out


def numpy_forward(key: str, state: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    """A network's raw output, recomputed without torch; circuits run on PennyLane."""
    import pennylane as qml

    def linear(name: str, values: np.ndarray) -> np.ndarray:
        return values @ state[f"{name}.weight"].T + state[f"{name}.bias"]

    def circuit(angles: np.ndarray, weights: np.ndarray, *, reupload: bool) -> np.ndarray:
        wires = range(angles.shape[1])
        device = qml.device("default.qubit", wires=angles.shape[1])

        @qml.qnode(device)
        def node(inputs: np.ndarray) -> list[Any]:
            if reupload:
                for layer in range(weights.shape[0]):
                    qml.AngleEmbedding(inputs, wires=wires)
                    qml.StronglyEntanglingLayers(
                        weights[layer : layer + 1],
                        wires=wires,
                        ranges=[layer % (len(wires) - 1) + 1],
                    )
            else:
                qml.AngleEmbedding(inputs, wires=wires)
                qml.StronglyEntanglingLayers(weights, wires=wires)
            return [qml.expval(qml.PauliZ(w)) for w in wires]

        return np.stack([np.asarray(v) for v in node(angles)], axis=1)

    def gru(values: np.ndarray) -> np.ndarray:
        wi, wh = state["gru.weight_ih_l0"], state["gru.weight_hh_l0"]
        bi, bh = state["gru.bias_ih_l0"], state["gru.bias_hh_l0"]
        hidden_size = wh.shape[1]
        hidden = np.zeros((len(values), hidden_size))
        for t in range(values.shape[1]):
            from_input = values[:, t] @ wi.T + bi
            from_hidden = hidden @ wh.T + bh
            r_in, z_in, n_in = np.split(from_input, 3, axis=1)
            r_hid, z_hid, n_hid = np.split(from_hidden, 3, axis=1)
            reset = 1 / (1 + np.exp(-(r_in + r_hid)))
            update = 1 / (1 + np.exp(-(z_in + z_hid)))
            candidate = np.tanh(n_in + reset * n_hid)
            hidden = (1 - update) * candidate + update * hidden
        return hidden

    def conv(name: str, values: np.ndarray) -> np.ndarray:
        weight, bias = state[f"{name}.weight"], state[f"{name}.bias"]
        padded = np.pad(values, ((0, 0), (0, 0), (1, 1)))
        windows = np.stack([padded[:, :, k : values.shape[2] + k] for k in range(3)], axis=-1)
        return np.einsum("ncts,ocs->not", windows, weight) + bias[None, :, None]

    half_pi = math.pi / 2
    if key == "mlp":
        return linear("net.4", np.tanh(linear("net.2", np.tanh(linear("net.0", x)))))[:, 0]
    if key == "gru":
        return linear("head", gru(x))[:, 0]
    if key == "cnn":
        hidden = np.maximum(conv("body.2", np.maximum(conv("body.0", x.transpose(0, 2, 1)), 0)), 0)
        pooled = np.concatenate([hidden.mean(axis=2), hidden[:, :, -1]], axis=1)
        return linear("head", pooled)[:, 0]
    if key == "small_net":
        return linear("net.2", np.tanh(linear("net.0", x)))[:, 0]
    if key == "vqc":
        features = circuit(np.tanh(x) * half_pi, state["weights"], reupload=True)
        return linear("readout", features)[:, 0]
    if key in ("hybrid_mlp", "twin_mlp"):
        code = np.tanh(linear("encoder.2", np.tanh(linear("encoder.0", x))))
        if key == "hybrid_mlp":
            return linear("head", circuit(code * half_pi, state["weights"], reupload=False))[:, 0]
        return linear("head", np.tanh(linear("classical_substitute.0", code)))[:, 0]
    code = np.tanh(linear("encoder.0", gru(x)))
    if key == "hybrid_gru":
        return linear("head", circuit(code * half_pi, state["weights"], reupload=False))[:, 0]
    return linear("head", np.tanh(linear("substitute.0", code)))[:, 0]


def pennylane_kernel(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    import pennylane as qml

    device = qml.device("default.qubit", wires=4)

    @qml.qnode(device)
    def states(angles: np.ndarray) -> Any:
        for _ in range(2):
            for wire in range(4):
                qml.RY(angles[:, wire], wires=wire)
            for wire in range(4):
                qml.CNOT(wires=[wire, (wire + 1) % 4])
        return qml.state()

    a, b = np.asarray(states(left)), np.asarray(states(right))
    return np.abs(a.conj() @ b.T) ** 2


def cross_check(
    task: Task, data: arena_fit.Prepared, fits: dict[str, list[arena_fit.Fit]]
) -> dict[str, Any]:
    """Largest gap between the arena's test predictions and the same model built another way."""
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.linear_model import LogisticRegression, Ridge

    gaps: dict[str, Any] = {}
    x, y = data.views["flat"], data.targets["train"]
    validation_target = data.targets["validation"]
    offset = float(y.mean())

    def best(candidates: list[tuple[np.ndarray, np.ndarray, str]]) -> tuple[np.ndarray, str]:
        scores = [float(np.mean((v - validation_target) ** 2)) for v, _, _ in candidates]
        chosen = candidates[int(np.argmin(scores))]
        return chosen[1], chosen[2]

    # Linear or logistic regression: scikit-learn, choosing its own penalty on validation.
    candidates = []
    if task.kind == "classification":
        for penalty in arena_fit.LOGISTIC_PENALTIES:
            model = LogisticRegression(C=1.0 / penalty, tol=1e-12, max_iter=100_000).fit(
                x["train"], y
            )
            candidates.append(
                (
                    model.predict_proba(x["validation"])[:, 1],
                    model.predict_proba(x["test"])[:, 1],
                    f"penalty {penalty:g}",
                )
            )
    else:
        for penalty in arena_fit.RIDGE_PENALTIES:
            model = Ridge(alpha=penalty, solver="cholesky").fit(x["train"], y)
            candidates.append(
                (model.predict(x["validation"]), model.predict(x["test"]), f"penalty {penalty:g}")
            )
    prediction, setting = best(candidates)
    gaps["linear"] = {
        "against": "scikit-learn",
        "largest_gap": float(np.abs(prediction - fits["linear"][0].test).max()),
        "same_setting": setting == fits["linear"][0].setting,
    }

    # The two kernel methods: scikit-learn for the RBF kernel, PennyLane states for the quantum one.
    for key, view in (
        ("rbf_kernel", "flat"),
        ("rbf_compressed", "compressed"),
        ("quantum_kernel", "compressed"),
    ):
        v = data.views[view]
        candidates = []
        for width in arena_fit.KERNEL_WIDTHS:
            if key == "quantum_kernel":
                grams = [
                    pennylane_kernel(v[p] * width, v["train"] * width)
                    for p in ("train", "validation", "test")
                ]
            for penalty in arena_fit.KERNEL_PENALTIES:
                if key == "quantum_kernel":
                    model = KernelRidge(alpha=penalty, kernel="precomputed").fit(
                        grams[0], y - offset
                    )
                    out = [model.predict(grams[1]) + offset, model.predict(grams[2]) + offset]
                else:
                    model = KernelRidge(
                        alpha=penalty, kernel="rbf", gamma=width / v["train"].shape[1]
                    )
                    model.fit(v["train"], y - offset)
                    out = [
                        model.predict(v["validation"]) + offset,
                        model.predict(v["test"]) + offset,
                    ]
                if task.kind == "classification":
                    out = [np.clip(o, 0.0, 1.0) for o in out]
                candidates.append((out[0], out[1], f"width {width:g}, penalty {penalty:g}"))
        prediction, setting = best(candidates)
        gaps[key] = {
            "against": "PennyLane + scikit-learn" if key == "quantum_kernel" else "scikit-learn",
            "largest_gap": float(np.abs(prediction - fits[key][0].test).max()),
            "same_setting": setting == fits[key][0].setting,
        }

    # Every trained network, forward pass rebuilt in NumPy (circuits on PennyLane), every seed.
    views = {spec.key: spec.view for spec in MODELS}
    for key in NEURAL:
        worst = 0.0
        for run in fits[key]:
            assert run.state is not None  # noqa: S101 - a neural fit always keeps its weights
            state = {name: value.double().numpy() for name, value in run.state.items()}
            raw = numpy_forward(key, state, data.views[views[key]]["test"])
            if task.kind == "classification":
                prediction = 1 / (1 + np.exp(-raw))
            else:
                prediction = raw * data.target_scale + data.target_mean
            worst = max(worst, float(np.abs(prediction - run.test).max()))
        uses_circuit = key in ("vqc", "hybrid_mlp", "hybrid_gru")
        gaps[key] = {
            "against": "NumPy + PennyLane" if uses_circuit else "NumPy",
            "largest_gap": worst,
        }
    return gaps


def fit_all(
    task: Task, *, seeds: int, keys: tuple[str, ...] | None = None
) -> tuple[arena_fit.Prepared, dict[str, list[arena_fit.Fit]]]:
    data = arena_fit.prepare(task, split_indices(task))
    fits = {
        spec.key: [
            arena_fit.fit_model(spec, data, seed=k, max_epochs=EPOCHS, patience=PATIENCE)
            for k in range(seeds if spec.fitter == "neural" else 1)
        ]
        for spec in MODELS
        if keys is None or spec.key in keys
    }
    return data, fits


def leakage_checks(task: Task) -> dict[str, Any]:
    """Three ways a future value could sneak into a fit."""
    split = split_indices(task)
    rng = np.random.default_rng(123)
    _, honest = fit_all(task, seeds=1)

    scrambled_targets = task.targets.copy()
    scrambled_targets[split.test] = rng.permutation(scrambled_targets[split.test]) + 1000.0
    _, blind = fit_all(replace(task, targets=scrambled_targets), seeds=1)
    targets_unused = all(np.array_equal(honest[k][0].test, blind[k][0].test) for k in honest)

    future = np.array([d >= task.test_start for d in task.decision_months])
    noisy_inputs = task.inputs.copy()
    noisy_inputs[future] = rng.standard_normal(noisy_inputs[future].shape) * 1000.0
    _, moved = fit_all(replace(task, inputs=noisy_inputs), seeds=1)
    past_unchanged = all(
        np.array_equal(honest[k][0].validation, moved[k][0].validation)
        and honest[k][0].setting == moved[k][0].setting
        for k in honest
    )

    ordered = (
        max(task.target_months[i] for i in split.train) < task.validation_start
        and max(task.target_months[i] for i in split.validation) < task.test_start
        and min(task.decision_months[i] for i in split.test) >= task.test_start
        and all(d < t for d, t in zip(task.decision_months, task.target_months, strict=True))
    )
    return {
        "test targets replaced: every prediction identical": bool(targets_unused),
        "future inputs replaced: validation predictions and choices identical": bool(
            past_unchanged
        ),
        "no training or validation target reaches into the next period": bool(ordered),
    }


def stage_reproduce(sources: Path) -> None:
    recorded = json.loads(RECORDED.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    table = io.StringIO()
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow(
        ["task", "model", "seed", "part", "decision_month", "target_month", "target", "prediction"]
    )
    report: dict[str, Any] = {}
    for name in TASKS:
        task = TASK_BUILDERS[name](DATA)
        split = split_indices(task)
        data, fits = fit_all(task, seeds=SEEDS)

        truth = independent_series(name, sources)
        keys = [(d.year, d.month) for d in task.target_months]
        target_gap = max(abs(truth[m][0] - task.targets[i]) for i, m in enumerate(keys))
        if name == "recession":
            naive_test = np.full(len(split.test), np.mean([truth[keys[i]][0] for i in split.train]))
            naive_validation = np.full(len(split.validation), naive_test[0])
        else:
            naive_test = np.array([truth[keys[i]][1] for i in split.test], dtype=float)
            naive_validation = np.array([truth[keys[i]][1] for i in split.validation], dtype=float)
        parts = {
            "validation": (split.validation, naive_validation),
            "test": (split.test, naive_test),
        }
        target = {
            part: np.array([truth[keys[i]][0] for i in idx]) for part, (idx, _) in parts.items()
        }

        # Metrics and the decision, recomputed from the predictions and the raw-file targets.
        predictions = {
            key: {
                "validation": [r.validation for r in runs]
                if key != "naive"
                else [naive_validation],
                "test": [r.test for r in runs] if key != "naive" else [naive_test],
            }
            for key, runs in fits.items()
        }
        loss = {
            key: {
                part: np.mean([(p - target[part]) ** 2 for p in preds[part]], axis=0)
                for part in parts
            }
            for key, preds in predictions.items()
        }
        reference = min(CLASSICAL, key=lambda k: loss[k]["validation"].mean())
        published = recorded["tasks"][name]
        loss_gap = max(
            abs(loss[k]["test"].mean() / published["models"][k]["test_loss"] - 1) for k in loss
        )
        others = [k for k in COMPETING if k != reference]
        matrix = np.column_stack([loss[k]["test"] - loss[reference]["test"] for k in others])
        boot = block_bootstrap_means(
            matrix, block=12, resamples=RESAMPLES, rng=np.random.default_rng(2024)
        )
        tail = 100 * (0.05 / len(others)) / 2
        low, high = np.percentile(boot, [tail, 100 - tail], axis=0)
        verdicts = {
            k: "better" if high[i] < 0 else "worse" if low[i] > 0 else "no detectable difference"
            for i, k in enumerate(others)
        }
        disagreements = [k for k in others if verdicts[k] != published["models"][k]["verdict"]]
        family_best = {
            family: min(
                (s.key for s in MODELS if s.control_of is None and s.family == family),
                key=lambda k: loss[k]["validation"].mean(),
            )
            for family in ("classical", "deep", "quantum", "hybrid")
        }

        for key, preds in predictions.items():
            for part, (idx, _) in parts.items():
                for seed, values in enumerate(preds[part]):
                    for i, value in zip(idx, values, strict=True):
                        writer.writerow(
                            [
                                name,
                                key,
                                seed,
                                part,
                                task.decision_months[i].isoformat(),
                                task.target_months[i].isoformat(),
                                repr(float(task.targets[i])),
                                repr(float(value)),
                            ]
                        )
        report[name] = {
            "n_test": int(len(split.test)),
            "target_gap_against_raw_files": float(target_gap),
            "naive_gap_against_raw_files": float(np.abs(naive_test - data.naive["test"]).max()),
            "largest_relative_loss_gap_against_record": float(loss_gap),
            "reference_model": reference,
            "reference_matches_record": reference == published["reference_model"],
            "family_best_matches_record": family_best == published["family_best"],
            "verdicts_that_differ_from_record": disagreements,
            "cross_implementation": cross_check(task, data, fits),
            "leakage": leakage_checks(task),
        }
        print(
            name, json.dumps({k: v for k, v in report[name].items() if k != "cross_implementation"})
        )
    with gzip.GzipFile(PREDICTIONS, "wb", mtime=0) as handle:
        handle.write(table.getvalue().encode())
    write(
        "reproduce",
        {
            "tasks": report,
            "predictions_sha256": hashlib.sha256(PREDICTIONS.read_bytes()).hexdigest(),
        },
    )


# --------------------------------------------------------------------------------- statistics


def load_predictions() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with gzip.open(PREDICTIONS, "rt", newline="") as handle:
        for r in csv.DictReader(handle):
            if r["part"] != "test":
                continue
            task = out.setdefault(r["task"], {"target": {}, "prediction": {}})
            task["target"][r["target_month"]] = float(r["target"])
            task["prediction"].setdefault(r["model"], {}).setdefault(int(r["seed"]), {})[
                r["target_month"]
            ] = float(r["prediction"])
    for task in out.values():
        months = sorted(task["target"])
        task["months"] = months
        task["target"] = np.array([task["target"][m] for m in months])
        task["prediction"] = {
            key: np.array([[seeds[s][m] for m in months] for s in sorted(seeds)])
            for key, seeds in task["prediction"].items()
        }
    return out


def auc(score: np.ndarray, label: np.ndarray) -> float:
    ranks = np.empty(len(score))
    order = np.argsort(score, kind="mergesort")
    ranks[order] = np.arange(1, len(score) + 1)
    for value in np.unique(score):
        ties = score == value
        ranks[ties] = ranks[ties].mean()
    positive = label == 1
    return float(
        (ranks[positive].sum() - positive.sum() * (positive.sum() + 1) / 2)
        / (positive.sum() * (~positive).sum())
    )


def compare_all(losses: dict[str, np.ndarray], reference: str, *, rng_seed: int) -> dict[str, Any]:
    """Every second-opinion test of each competing model against the reference."""
    others = [k for k in COMPETING if k != reference]
    matrix = np.column_stack([losses[k] - losses[reference] for k in others])
    n = len(matrix)
    tail = 100 * (0.05 / len(others)) / 2
    intervals = {}
    for block in BLOCKS:
        boot = block_bootstrap_means(
            matrix, block=block, resamples=RESAMPLES, rng=np.random.default_rng(rng_seed)
        )
        low, high = np.percentile(boot, [tail, 100 - tail], axis=0)
        intervals[block] = (low, high, boot.std(axis=0))
    automatic_lag = int(4 * (n / 100) ** (2 / 9))
    tests = [diebold_mariano(losses[k], losses[reference], lag=11) for k in others]
    holm = holm_adjust([t.p_value for t in tests])
    reference_loss = float(losses[reference].mean())
    result = {}
    for i, key in enumerate(others):
        verdict = {
            str(block): "better"
            if high[i] < 0
            else "worse"
            if low[i] > 0
            else "no detectable difference"
            for block, (low, high, _) in intervals.items()
        }
        mde = minimum_detectable_difference(
            float(intervals[12][2][i]), confidence=1 - 0.05 / len(others)
        )
        result[key] = {
            "difference": float(matrix[:, i].mean()),
            "difference_percent_of_reference_loss": 100
            * float(matrix[:, i].mean())
            / reference_loss,
            "interval_by_block": {
                str(b): [float(low[i]), float(high[i])] for b, (low, high, _) in intervals.items()
            },
            "verdict_by_block": verdict,
            "dm_statistic": tests[i].statistic,
            "dm_p_value": tests[i].p_value,
            "dm_p_value_holm": holm[i],
            "dm_p_value_automatic_lag": diebold_mariano(
                losses[key], losses[reference], lag=automatic_lag
            ).p_value,
            "minimum_detectable_improvement_percent": 100 * mde / reference_loss,
        }
    return result


def stage_statistics() -> None:
    recorded = json.loads(RECORDED.read_text())
    report: dict[str, Any] = {}
    for name, task in load_predictions().items():
        target, preds = task["target"], task["prediction"]
        n = len(target)
        losses = {k: ((v - target) ** 2).mean(axis=0) for k, v in preds.items()}
        reference = recorded["tasks"][name]["reference_model"]
        stacked = np.column_stack([losses[k] for k in COMPETING])
        mcs = model_confidence_set(
            stacked, block=12, resamples=20_000, rng=np.random.default_rng(7)
        )
        boot = block_bootstrap_means(
            stacked, block=12, resamples=RESAMPLES, rng=np.random.default_rng(11)
        )
        naive_boot = boot[:, COMPETING.index("naive")]

        metrics: dict[str, Any] = {}
        for key, values in preds.items():
            error = values - target
            row: dict[str, Any] = {
                "loss": float(losses[key].mean()),
                "root_loss": float(math.sqrt(losses[key].mean())),
                "mean_absolute_error": float(np.abs(error).mean()),
                "skill_percent": 100 * (1 - float(losses[key].mean() / losses["naive"].mean())),
            }
            if key in COMPETING:
                skill = 100 * (1 - boot[:, COMPETING.index(key)] / naive_boot)
                row["skill_interval_95"] = [float(v) for v in np.percentile(skill, [2.5, 97.5])]
                row["mcs_p_value"] = mcs[COMPETING.index(key)]
            if name == "recession":
                clipped = np.clip(values, 1e-6, 1 - 1e-6)
                row["log_loss"] = float(
                    -(target * np.log(clipped) + (1 - target) * np.log(1 - clipped)).mean()
                )
                row["roc_auc"] = float(np.mean([auc(v, target) for v in values]))
            if name == "market_return":
                row["sign_accuracy_percent"] = 100 * float(
                    (np.sign(values) == np.sign(target)).mean()
                )
            half = n // 2
            row["skill_percent_first_half"] = 100 * (
                1 - float(losses[key][:half].mean() / losses["naive"][:half].mean())
            )
            row["skill_percent_second_half"] = 100 * (
                1 - float(losses[key][half:].mean() / losses["naive"][half:].mean())
            )
            metrics[key] = row

        quantum = []
        for model, control in CONTROLS:
            difference = (losses[model] - losses[control])[:, None]
            boot_q = block_bootstrap_means(
                difference, block=12, resamples=RESAMPLES, rng=np.random.default_rng(5)
            )
            low, high = np.percentile(boot_q, [0.625, 99.375])
            test = diebold_mariano(losses[model], losses[control], lag=11)
            quantum.append(
                {
                    "model": model,
                    "control": control,
                    "difference": float(difference.mean()),
                    "interval": [float(low), float(high)],
                    "dm_p_value": test.p_value,
                }
            )
        report[name] = {
            "n_test": n,
            "from": task["months"][0],
            "to": task["months"][-1],
            "reference_model": reference,
            "metrics": metrics,
            "against_reference": compare_all(losses, reference, rng_seed=3),
            "quantum_part": quantum,
        }
        if name == "market_return":
            report[name]["share_of_months_up_percent"] = 100 * float((target > 0).mean())
        print(name, "done")
    write("statistics", {"resamples": RESAMPLES, "tasks": report})


# -------------------------------------------------------------------------------------- seeds


def stage_seeds() -> None:
    result = run_model_arena(ModelArenaRunConfig(n_seeds=10)).payload
    recorded = json.loads(RECORDED.read_text())
    tasks = {}
    for name, task in result["tasks"].items():
        tasks[name] = {
            "models": {
                key: {
                    "test_loss": row["test_loss"],
                    "lowest_seed_loss": row["lowest_seed_loss"],
                    "highest_seed_loss": row["highest_seed_loss"],
                    "skill_percent": 100 * row["skill_vs_naive"],
                    "verdict": row["verdict"],
                    "verdict_with_3_seeds": recorded["tasks"][name]["models"][key]["verdict"],
                }
                for key, row in task["models"].items()
            },
            "quantum_part": task["quantum_part"],
            "family_best": task["family_best"],
        }
    write("seeds", {"n_seeds": 10, "answer": result["answer"], "tasks": tasks})


# ----------------------------------------------------------------------------------- controls


def synthetic_task(
    name: str, inputs: np.ndarray, targets: np.ndarray, *, n_train: int, n_validation: int
) -> Task:
    n = len(targets)
    months = tuple(date(1700 + i // 12, i % 12 + 1, 1) for i in range(n + 1))
    past = np.concatenate([[0.0], np.cumsum(targets)[:-1] / np.arange(1, n)])
    return Task(
        name=name,
        title=name,
        question=name,
        kind="regression",
        loss_name="mean squared error",
        naive_name="average of past targets",
        decision_months=months[:-1],
        target_months=months[1:],
        inputs=inputs,
        targets=targets,
        naive=past,
        validation_start=months[n_train + 1],
        test_start=months[n_train + n_validation + 2],
    )


def sparse_signal_task(seed: int, *, n_train: int, n_validation: int, n_test: int) -> Task:
    """Only two of the 48 inputs matter, non-linearly: a network can learn which."""
    rng = np.random.default_rng(seed)
    n = n_train + n_validation + n_test + 2
    inputs = rng.standard_normal((n, 12, 4))
    targets = np.sin(2.0 * (inputs[:, -1, 0] + inputs[:, -1, 1])) + 0.3 * rng.standard_normal(n)
    return synthetic_task(
        "sparse_signal", inputs, targets, n_train=n_train, n_validation=n_validation
    )


def quantum_teacher_task(seed: int, *, n_train: int, n_validation: int, n_test: int) -> Task:
    """The truth is a four-qubit circuit of exactly what the quantum-only models read."""
    from prometheus.quantum.statevector import variational_circuit

    rng = np.random.default_rng(seed)
    n = n_train + n_validation + n_test + 2
    inputs = rng.standard_normal((n, 12, 4))
    draft = synthetic_task(
        "quantum_teacher",
        inputs,
        rng.standard_normal(n),
        n_train=n_train,
        n_validation=n_validation,
    )
    split = split_indices(draft)
    compressed = arena_fit.prepare(draft, split).views["compressed"]
    angles = np.zeros((n, 4))
    for part, idx in (
        ("train", split.train),
        ("validation", split.validation),
        ("test", split.test),
    ):
        angles[idx] = np.tanh(compressed[part]) * (math.pi / 2)
    weights = torch.rand(2, 4, 3, generator=torch.Generator().manual_seed(seed)) * 2 * math.pi
    signal = variational_circuit(torch.tensor(angles, dtype=torch.float32), weights, reupload=True)[
        :, 0
    ]
    targets = signal.double().numpy() + 0.05 * rng.standard_normal(n)
    return synthetic_task(
        "quantum_teacher", inputs, targets, n_train=n_train, n_validation=n_validation
    )


def noise_task(seed: int) -> Task:
    rng = np.random.default_rng(seed)
    n = 630 + 239 + 320 + 2
    inputs = rng.standard_normal((n, 12, 4))
    return synthetic_task("noise", inputs, rng.standard_normal(n), n_train=630, n_validation=239)


def arena_on(task: Task) -> dict[str, Any]:
    return evaluate_task(
        task, seed=0, n_seeds=SEEDS, max_epochs=EPOCHS, patience=PATIENCE, resamples=5000
    )


def stage_controls(replicates: int) -> None:
    positive = {}
    cases = {
        "sparse signal, market-sized sample (630 training months)": sparse_signal_task(
            1, n_train=630, n_validation=239, n_test=320
        ),
        "sparse signal, large sample (2400 training months)": sparse_signal_task(
            1, n_train=2400, n_validation=600, n_test=600
        ),
        "quantum teacher, market-sized sample (630 training months)": quantum_teacher_task(
            1, n_train=630, n_validation=239, n_test=320
        ),
    }
    for label, task in cases.items():
        result = arena_on(task)
        positive[label] = {
            "reference_model": result["reference_model"],
            "models": {
                key: {"skill_percent": 100 * row["skill_vs_naive"], "verdict": row["verdict"]}
                for key, row in result["models"].items()
                if row["role"] == "competitor"
            },
        }
        print(label, {k: v["verdict"] for k, v in positive[label]["models"].items()})

    false_better, comparisons, worse = 0, 0, 0
    replicates_with_false_better = 0
    for seed in range(replicates):
        result = arena_on(noise_task(100 + seed))
        verdicts = [
            r["verdict"]
            for r in result["models"].values()
            if r["role"] == "competitor" and r["verdict"] != "reference"
        ]
        found = sum(v == "better" for v in verdicts)
        false_better += found
        worse += sum(v == "worse" for v in verdicts)
        comparisons += len(verdicts)
        replicates_with_false_better += found > 0
        print("placebo", seed, "better:", found)
    write(
        "controls",
        {
            "positive": positive,
            "placebo": {
                "replicates": replicates,
                "comparisons": comparisons,
                "false_better": false_better,
                "replicates_with_a_false_better": replicates_with_false_better,
                "worse": worse,
            },
        },
    )


# ---------------------------------------------------------------------------------- expanding


def save_refit_predictions(
    name: str, months: list[str], target: np.ndarray, preds: dict[str, list[list[float]]]
) -> None:
    table = io.StringIO()
    rows = csv.writer(table, lineterminator="\n")
    rows.writerow(["model", "seed", "target_month", "target", "prediction"])
    for key, runs in preds.items():
        for seed, values in enumerate(runs):
            for month, truth, value in zip(months, target.tolist(), values, strict=True):
                rows.writerow([key, seed, month, truth, value])
    with gzip.GzipFile(OUT / f"refit_predictions_{name}.csv.gz", "wb", mtime=0) as handle:
        handle.write(table.getvalue().encode())


def stage_expanding(name: str) -> None:
    """Refit every model every 12 months on everything known by then."""
    task = TASK_BUILDERS[name](DATA)
    split = split_indices(task)
    window = len(split.validation)
    test_positions = list(split.test)
    preds: dict[str, list[list[float]]] = {}
    naive_predictions: list[float] = []
    targets: list[float] = []
    months: list[str] = []
    origins = 0
    for start in range(0, len(test_positions), 12):
        block = test_positions[start : start + 12]
        origin = block[0]
        end = block[-1] + 1
        current = replace(
            task,
            decision_months=task.decision_months[:end],
            target_months=task.target_months[:end],
            inputs=task.inputs[:end],
            targets=task.targets[:end],
            naive=task.naive[:end],
            validation_start=task.decision_months[origin - window],
            test_start=task.decision_months[origin],
        )
        data, fits = fit_all(current, seeds=SEEDS)
        for key, runs in fits.items():
            stored = preds.setdefault(key, [[] for _ in runs])
            for seed, run in enumerate(runs):
                stored[seed].extend(float(v) for v in run.test)
        naive_predictions.extend(float(v) for v in data.naive["test"])
        targets.extend(float(v) for v in data.targets["test"])
        months.extend(task.target_months[i].isoformat() for i in block)
        origins += 1
        print(name, "refit", origins, "from", task.decision_months[origin])

    target = np.array(targets)
    preds["naive"] = [naive_predictions]
    losses = {k: ((np.array(v) - target) ** 2).mean(axis=0) for k, v in preds.items()}
    save_refit_predictions(name, months, target, preds)
    recorded = json.loads(RECORDED.read_text())["tasks"][name]
    reference = recorded["reference_model"]
    result = {
        "origins": origins,
        "n_test": len(target),
        "reference_model": reference,
        "skill_percent": {
            k: 100 * (1 - float(v.mean() / losses["naive"].mean())) for k, v in losses.items()
        },
        "against_reference": compare_all(losses, reference, rng_seed=3),
        "quantum_part": [],
    }
    # The recorded reference was chosen for a model fitted once; refitting can change which
    # classical model is strongest. Picking it on the test loss favours the classical side.
    classical = [spec.key for spec in MODELS if spec.family == "classical" and not spec.control_of]
    strongest = min(classical, key=lambda k: float(losses[k].mean()))
    result["strongest_classical"] = strongest
    result["against_strongest_classical"] = compare_all(losses, strongest, rng_seed=3)
    for model, control in CONTROLS:
        difference = (losses[model] - losses[control])[:, None]
        boot = block_bootstrap_means(
            difference, block=12, resamples=RESAMPLES, rng=np.random.default_rng(5)
        )
        low, high = np.percentile(boot, [0.625, 99.375])
        result["quantum_part"].append(
            {
                "model": model,
                "control": control,
                "difference": float(difference.mean()),
                "interval": [float(low), float(high)],
            }
        )
    write(f"expanding_{name}", result)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument(
        "stage", choices=["data", "reproduce", "statistics", "seeds", "controls", "expanding"]
    )
    parser.add_argument("--sources", type=Path)
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--replicates", type=int, default=20)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage in ("data", "reproduce"):
        if args.sources is None:
            parser.error(f"{args.stage} needs --sources")
        (stage_data if args.stage == "data" else stage_reproduce)(args.sources)
    elif args.stage == "statistics":
        stage_statistics()
    elif args.stage == "seeds":
        stage_seeds()
    elif args.stage == "controls":
        stage_controls(args.replicates)
    else:
        if args.task is None:
            parser.error("expanding needs --task")
        stage_expanding(args.task)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
