"""Track T panel T16: next day's 1% and 5% value at risk of the 15 daily portfolios.

The portfolios are the second arena's (three Fama-French regions, twelve US industries; the daily
file `french_daily_total_returns.csv`), read through `arena.v2.sources` without changing it. The
panel starts on 1990-07-02, the regions' first day, so every series covers the same days and the
split by target day puts each day in one part for all of them. No S&P 500 file is read (the
confirmatory E3 data are separate).

The target is the next day's log return in percent; the panel is a regression on it until the
arena has a quantile kind, and the pinball loss at 1% and 5% with the Kupiec and Christoffersen
tests (protocol section 5) is computed from quantile forecasts then. The basic rules are the
textbook VaR benchmarks: 250-day historical simulation and RiskMetrics (EWMA, normal).

Inputs (section 8.1): HAR volatility terms (the day, the last 5, the last 22), the RiskMetrics
EWMA volatility (an IGARCH(1,1) with the fixed decay 0.94: a GARCH-type forecast with nothing
fitted; fitted GARCH models are in the model list), the leverage term (the negative part of the
return) and the 22-day downside semivolatility. Each is computed from the returns up to its own
day only.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path

import numpy as np

from prometheus.arena.v2 import sources
from prometheus.arena.v2.problems import Problem
from prometheus.selection.panels.core import (
    PANEL_MANIFESTS,
    PROTOCOL,
    Channel,
    DataError,
    Split,
    split_dates,
    write_manifest,
)

START = np.datetime64("1990-07-02", "D")
WINDOW = 22
LOOKBACKS = (5, 22)
HISTORY = 250
"""Days of the historical-simulation rule; also the warm-up before the first sample."""
DECAY = 0.94
Z = {"q01": -2.3263478740408408, "q05": -1.6448536269514722}
"""Standard normal quantiles at 1% and 5%."""
CUTS = (0.3, 0.6, 0.8)
"""Where the look-ahead check truncates each series (shares of its days)."""

T16_CHANNELS = (
    Channel("return", "R", "log return of the day, percent"),
    Channel("abs_return", "R", "absolute log return of the day, percent"),
    Channel("rv_week", "E", "root mean squared return over the last 5 days (HAR)"),
    Channel("rv_month", "E", "root mean squared return over the last 22 days (HAR)"),
    Channel("ewma_vol", "E", f"RiskMetrics EWMA volatility, decay {DECAY:g} (IGARCH(1,1))"),
    Channel("leverage", "E", "negative part of the return (leverage effect)"),
    Channel("downside_vol", "E", "root mean squared negative return over the last 22 days"),
)


def _rolling_rms(x: np.ndarray, k: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    if len(x) >= k:
        squares = np.concatenate([[0.0], np.cumsum(x**2)])
        out[k - 1 :] = np.sqrt((squares[k:] - squares[:-k]) / k)
    return out


def ewma_volatility(r: np.ndarray, decay: float = DECAY, start: int = WINDOW) -> np.ndarray:
    """sigma[t]**2 = decay * sigma[t - 1]**2 + (1 - decay) * r[t]**2, started at the mean square
    of the first `start` days (NaN before)."""
    out = np.full(len(r), np.nan)
    if len(r) < start:
        return out
    variance = float(np.mean(r[:start] ** 2))
    out[start - 1] = np.sqrt(variance)
    for t in range(start, len(r)):
        variance = decay * variance + (1.0 - decay) * float(r[t]) ** 2
        out[t] = np.sqrt(variance)
    return out


def channels(r: np.ndarray) -> np.ndarray:
    """(T, C) for one series' daily log returns in percent; row t uses r[: t + 1] only."""
    return np.column_stack(
        [
            r,
            np.abs(r),
            _rolling_rms(r, 5),
            _rolling_rms(r, WINDOW),
            ewma_volatility(r),
            np.minimum(r, 0.0),
            _rolling_rms(np.minimum(r, 0.0), WINDOW),
        ]
    )


def historical_quantile(r: np.ndarray, t: np.ndarray, q: float, days: int = HISTORY) -> np.ndarray:
    """The q-quantile of the `days` returns ending at each t (NaN before)."""
    return np.array(
        [np.quantile(r[i - days + 1 : i + 1], q) if i >= days - 1 else np.nan for i in t]
    )


def read_portfolios(data_dir: Path = sources.DATA_DIR) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Name -> (days from START, daily log returns in percent), the arena's 15 portfolios."""
    rows = sources.read_checked(sources.DAILY_FILE, data_dir)
    header, body = rows[0], rows[1:]
    days = np.array([np.datetime64(row[0], "D") for row in body])
    wanted = (*sources.REGIONS, *sources.INDUSTRIES)
    out = {}
    for name in wanted:
        column = header.index(name)
        present = np.array([row[column] != "" for row in body]) & (days >= START)
        simple = np.array([float(row[column]) for row, p in zip(body, present, strict=True) if p])
        if np.any(simple <= -100.0):
            raise DataError(f"{name}: a daily return of -100% or less")
        out[name] = (days[present], 100.0 * np.log1p(simple / 100.0))
    first = {str(p[0]) for p, _ in out.values()}
    if len(first) != 1:
        raise DataError(f"the portfolios start on different days: {sorted(first)}")
    return out


def lookahead(
    series: dict[str, tuple[np.ndarray, np.ndarray]],
    build: Callable[[np.ndarray], np.ndarray] = channels,
) -> list[str]:
    """Rebuild each series' channels from its returns truncated at `CUTS` and compare."""
    problems = []
    for name, (_, r) in series.items():
        full = build(r)
        for share in CUTS:
            k = int(share * len(r))
            short = build(r[:k])
            same = np.isclose(full[:k], short, rtol=1e-9, atol=1e-9) | (
                np.isnan(full[:k]) & np.isnan(short)
            )
            if not same.all():
                problems.append(f"{name} at {share:g}: channels read later values")
    return problems


def build_t16(data_dir: Path = sources.DATA_DIR) -> tuple[Problem, Split, list[str]]:
    series = read_portfolios(data_dir)
    names = tuple(series)
    parts: dict[str, list[np.ndarray]] = {
        k: [] for k in ("windows", "target", "series", "decision", "day", *Z, "hs01", "hs05")
    }
    values = {}
    for index, name in enumerate(names):
        days, r = series[name]
        x = channels(r)
        complete = np.isfinite(x).all(axis=1)
        t = np.arange(HISTORY - 1, len(r) - 1)
        t = t[np.array([complete[i - WINDOW + 1 : i + 1].all() for i in t])]
        parts["windows"].append(np.stack([x[i - WINDOW + 1 : i + 1] for i in t]).astype(np.float32))
        parts["target"].append(r[t + 1])
        parts["series"].append(np.full(len(t), index))
        parts["decision"].append(days[t])
        parts["day"].append(days[t + 1])
        sigma = x[t, 4]
        for key, z in Z.items():
            parts[key].append(z * sigma)
        parts["hs01"].append(historical_quantile(r, t, 0.01))
        parts["hs05"].append(historical_quantile(r, t, 0.05))
        values[index] = (days, r)
    joined = {k: np.concatenate(v) for k, v in parts.items()}
    day = joined["day"]
    split = split_dates(day, gap=1)
    train_end = np.datetime64(split.train[1], "D")
    val_start, val_end = (np.datetime64(d, "D") for d in split.validation)
    test_start = np.datetime64(split.test[0], "D")
    rows = np.arange(len(day))
    problem = Problem(
        name="t16_value_at_risk",
        title="Next day's 1% and 5% value at risk, 15 portfolios (daily)",
        track="N",
        kind="regression",
        channel_names=tuple(c.name for c in T16_CHANNELS),
        scaled_channels=tuple(c.scaled for c in T16_CHANNELS),
        windows=joined["windows"],
        static=np.zeros((len(day), 0)),
        target=joined["target"],
        series=joined["series"],
        series_names=names,
        decision_month=joined["decision"],
        target_month=day,
        train=rows[day <= train_end],
        validation=rows[(day >= val_start) & (day <= val_end)],
        test=rows[day >= test_start],
        basic={
            "historical_simulation_q01": joined["hs01"],
            "historical_simulation_q05": joined["hs05"],
            "riskmetrics_q01": joined["q01"],
            "riskmetrics_q05": joined["q05"],
        },
        lookbacks=LOOKBACKS,
        values=values,
        target_channel=0,
    )
    return problem, split, lookahead(series)


def manifest(problem: Problem, split: Split) -> dict[str, object]:
    """Dates, counts and digests only."""
    digest = hashlib.sha256()
    for array in (problem.windows, problem.target, problem.series):
        digest.update(np.ascontiguousarray(array).tobytes())
    digest.update(problem.target_month.astype("datetime64[D]").astype(np.int64).tobytes())
    return {
        "panel": "T16",
        "problem": problem.name,
        "title": problem.title,
        "protocol": PROTOCOL,
        "kind": "quantile (a regression on the return until the arena has a quantile kind)",
        "quantiles": [0.01, 0.05],
        "frequency": "D",
        "horizon_periods": 1,
        "window_periods": problem.max_lookback,
        "lookbacks": list(problem.lookbacks),
        "split": split.as_dict(),
        "samples": {
            "train": len(problem.train),
            "validation": len(problem.validation),
            "test": len(problem.test),
        },
        "series": list(problem.series_names),
        "channels": [
            {"name": c.name, "group": c.group, "scaled": c.scaled, "definition": c.definition}
            for c in T16_CHANNELS
        ],
        "basic_rules": sorted(problem.basic),
        "target_channel": problem.target_channel,
        "sources": {sources.DAILY_FILE: "checked by arena.v2.sources.read_checked"},
        "lookahead_check": {"cuts": [f"{c:g} of each series" for c in CUTS], "problems": 0},
        "timing": [
            "a day's return is known at its close, when the next day is forecast",
            f"the panel starts on {START}, the regions' first day; the first sample follows "
            f"{HISTORY} days of history (historical simulation)",
            "no S&P 500 file and no confirmatory data are read",
        ],
        "fingerprint_sha256": digest.hexdigest(),
        "note": "Written before any model was fitted on this panel. Research evidence only.",
    }


def record(
    directory: Path = PANEL_MANIFESTS, write: bool = True, data_dir: Path = sources.DATA_DIR
) -> dict[str, object]:
    problem, split, problems = build_t16(data_dir)
    if problems:
        raise DataError(f"T16: look-ahead check failed: {problems[:5]}")
    entry = manifest(problem, split)
    if write:
        write_manifest(entry, directory)
    return entry
