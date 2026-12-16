"""The problems of the second arena, in one shape that every model reads.

A `Problem` is a set of samples (one series at one month). Each sample has a window of past monthly
channels in raw units, a few values already known about the target month, the target, and the basic
rules' forecasts. Track N problems are the three panels of the protocol; track E problems are the
four problems of the first arena, rebuilt from `prometheus.arena.tasks` so that both arenas score
the same samples.

Standardisation uses each series' training samples only (`scaled`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path
from typing import Literal

import numpy as np

from prometheus.arena import tasks as v1
from prometheus.arena.v2 import sources
from prometheus.data_ingestion.french_factors import load_cached_ff3_snapshot
from prometheus.data_ingestion.kaggle_cpi_index import load_cpi_index
from prometheus.data_ingestion.kaggle_sp500 import load_daily_closes

Kind = Literal["classification", "regression"]
MAX_LOOKBACK = 36
MIN_DAYS = 15
Daily = tuple[np.ndarray, np.ndarray]
"""(days as datetime64[D], log returns as decimals) of one series."""


@dataclass(frozen=True)
class Problem:
    name: str
    title: str
    track: Literal["N", "E"]
    kind: Kind
    channel_names: tuple[str, ...]
    scaled_channels: tuple[bool, ...]
    """False for channels already on a unit scale (the calendar month), which are not rescaled."""
    windows: np.ndarray
    """(n, L, C), raw units; the last step is the decision month."""
    static: np.ndarray
    """(n, S): sine and cosine of the target's calendar month; S is 0 where it says nothing."""
    target: np.ndarray
    series: np.ndarray
    series_names: tuple[str, ...]
    decision_month: np.ndarray
    target_month: np.ndarray
    """datetime64[M]"""
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    basic: Mapping[str, np.ndarray]
    lookbacks: tuple[int, ...]
    values: Mapping[int, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    """series -> (months, the series whose next value is the target); empty for classification."""
    daily: Mapping[int, Daily] = field(default_factory=dict)
    target_channel: int | None = None
    """The window channel that holds past values of the target (None for a classification)."""

    @property
    def n_channels(self) -> int:
        return int(self.windows.shape[2])

    @property
    def max_lookback(self) -> int:
        return int(self.windows.shape[1])

    def __post_init__(self) -> None:
        n = len(self.target)
        for name, array in (
            ("windows", self.windows),
            ("static", self.static),
            ("series", self.series),
            ("decision_month", self.decision_month),
            ("target_month", self.target_month),
            *self.basic.items(),
        ):
            if len(array) != n:
                raise ValueError(f"{self.name}: {name} does not align with the targets")
        if not (np.isfinite(self.windows).all() and np.isfinite(self.target).all()):
            raise ValueError(f"{self.name}: non-finite values")
        if not (len(self.train) and len(self.validation)):
            raise ValueError(f"{self.name}: training and validation need samples")
        if np.any(self.decision_month >= self.target_month):
            raise ValueError(f"{self.name}: a decision month must precede its target month")


@dataclass(frozen=True)
class Scaled:
    x: np.ndarray
    """(n, L, C) float32, each series' channels standardised on its own training windows."""
    static: np.ndarray
    y: np.ndarray
    """The target in the same units a model predicts in: standardised for regression."""
    center: np.ndarray
    scale: np.ndarray
    """Per sample; 0 and 1 for classification."""


def scaled(problem: Problem, train: np.ndarray | None = None) -> Scaled:
    """Standardise with the statistics of `train` samples only (default: the training part)."""
    rows = problem.train if train is None else train
    n, _, c = problem.windows.shape
    mean = np.zeros((len(problem.series_names), c))
    spread = np.ones((len(problem.series_names), c))
    center = np.zeros(n)
    scale = np.ones(n)
    wanted = np.asarray(problem.scaled_channels)
    for s in range(len(problem.series_names)):
        own = rows[problem.series[rows] == s]
        everywhere = problem.series == s
        if not len(own):
            if everywhere.any():
                raise ValueError(f"{problem.name}: series {problem.series_names[s]} never trains")
            continue
        inputs = problem.windows[own]
        mean[s] = np.where(wanted, inputs.mean(axis=(0, 1)), 0.0)
        deviation = inputs.std(axis=(0, 1))
        spread[s] = np.where(wanted & (deviation > 0.0), deviation, 1.0)
        if problem.kind == "regression":
            center[everywhere] = problem.target[own].mean()
            scale[everywhere] = problem.target[own].std() or 1.0
            if problem.target_channel is not None:
                # past values of the target are read in the units the target is predicted in
                mean[s, problem.target_channel] = center[everywhere][0]
                spread[s, problem.target_channel] = scale[everywhere][0]
    x = (problem.windows - mean[problem.series][:, None, :]) / spread[problem.series][:, None, :]
    return Scaled(
        x=x.astype(np.float32),
        static=problem.static.astype(np.float32),
        y=((problem.target - center) / scale).astype(np.float32),
        center=center,
        scale=scale,
    )


def development(problem: Problem) -> Problem:
    """The problem with every test sample removed, and the series cut before the first test target.

    Choosing hyperparameters is given this and nothing else, so no setting can read the test period.
    """
    if not len(problem.test):
        return problem
    first = problem.target_month[problem.test].min()
    rows = np.sort(np.concatenate([problem.train, problem.validation]))
    position = np.full(len(problem.target), -1)
    position[rows] = np.arange(len(rows))
    values = {
        k: (months[months < first], series[months < first])
        for k, (months, series) in problem.values.items()
    }
    daily = {
        k: (days[days < first.astype("datetime64[D]")], logs[days < first.astype("datetime64[D]")])
        for k, (days, logs) in problem.daily.items()
    }
    return replace(
        problem,
        windows=problem.windows[rows],
        static=problem.static[rows],
        target=problem.target[rows],
        series=problem.series[rows],
        decision_month=problem.decision_month[rows],
        target_month=problem.target_month[rows],
        train=position[problem.train],
        validation=position[problem.validation],
        test=np.arange(0),
        basic={k: v[rows] for k, v in problem.basic.items()},
        values=values,
        daily=daily,
    )


def month_index(value: date) -> np.datetime64:
    return np.datetime64(f"{value.year:04d}-{value.month:02d}", "M")


def _calendar(months: np.ndarray) -> np.ndarray:
    number = months.astype("datetime64[M]").astype(int) % 12
    angle = 2.0 * math.pi * number / 12.0
    return np.column_stack([np.sin(angle), np.cos(angle)])


def _basic_rules(values: np.ndarray, t: np.ndarray, *, seasonal: bool) -> dict[str, np.ndarray]:
    """Forecasts of values[t + 1] made from values[: t + 1] alone."""
    total = np.cumsum(values)
    rules = {
        "persistence": values[t],
        "expanding_mean": total[t] / (t + 1),
        "mean_12": np.array([values[max(0, i - 11) : i + 1].mean() for i in t]),
    }
    if seasonal:
        rules["seasonal_naive"] = values[t - 11]
    return rules


@dataclass
class _Parts:
    windows: list[np.ndarray] = field(default_factory=list)
    target: list[np.ndarray] = field(default_factory=list)
    series: list[np.ndarray] = field(default_factory=list)
    decision: list[np.ndarray] = field(default_factory=list)
    month: list[np.ndarray] = field(default_factory=list)
    basic: list[dict[str, np.ndarray]] = field(default_factory=list)


def _add(
    parts: _Parts,
    index: int,
    months: np.ndarray,
    channels: np.ndarray,
    values: np.ndarray,
    *,
    seasonal: bool,
    zero: bool = False,
) -> None:
    """One series: inputs end at month t, the target is values[t + 1]."""
    t = np.arange(MAX_LOOKBACK - 1, len(values) - 1)
    parts.windows.append(np.stack([channels[i - MAX_LOOKBACK + 1 : i + 1] for i in t]))
    parts.target.append(values[t + 1])
    parts.series.append(np.full(len(t), index))
    parts.decision.append(months[t])
    parts.month.append(months[t + 1])
    rules = _basic_rules(values, t, seasonal=seasonal)
    if zero:
        rules["zero"] = np.zeros(len(t))
    parts.basic.append(rules)


def _assemble(
    parts: _Parts,
    *,
    name: str,
    title: str,
    channel_names: tuple[str, ...],
    scaled_channels: tuple[bool, ...],
    series_names: tuple[str, ...],
    train_end: str,
    validation_end: str,
    calendar_static: bool,
    values: Mapping[int, tuple[np.ndarray, np.ndarray]],
    target_channel: int,
    daily: Mapping[int, Daily] | None = None,
) -> Problem:
    month = np.concatenate(parts.month)
    target = np.concatenate(parts.target)
    end_train, end_validation = np.datetime64(train_end, "M"), np.datetime64(validation_end, "M")
    last = month_index(sources.END_MONTH)
    keep = month <= last
    rows = np.arange(len(month))
    return Problem(
        name=name,
        title=title,
        track="N",
        kind="regression",
        channel_names=channel_names,
        scaled_channels=scaled_channels,
        windows=np.concatenate(parts.windows),
        static=_calendar(month) if calendar_static else np.zeros((len(month), 0)),
        target=target,
        series=np.concatenate(parts.series),
        series_names=series_names,
        decision_month=np.concatenate(parts.decision),
        target_month=month,
        train=rows[keep & (month <= end_train)],
        validation=rows[keep & (month > end_train) & (month <= end_validation)],
        test=rows[keep & (month > end_validation)],
        basic={k: np.concatenate([b[k] for b in parts.basic]) for k in parts.basic[0]},
        lookbacks=(6, 12, 24, 36),
        values=values,
        daily=daily or {},
        target_channel=target_channel,
    )


def inflation_panel(
    data_dir: Path = sources.DATA_DIR, countries: tuple[str, ...] | None = None
) -> Problem:
    """N1: next month's annualised CPI inflation in each country."""
    rows = sources.read_checked(sources.CPI_FILE, data_dir)
    header, body = rows[0][1:], rows[1:]
    months = np.array([np.datetime64(r[0], "M") for r in body])
    chosen = tuple(header) if countries is None else countries
    parts, values = _Parts(), {}
    for index, area in enumerate(chosen):
        column = header.index(area) + 1
        present = np.array([r[column] != "" for r in body])
        level = np.array([float(r[column]) for r, p in zip(body, present, strict=True) if p])
        own = months[present]
        if np.any(np.diff(own).astype(int) != 1):
            raise sources.DataError(f"{area}: gap in the index")
        inflation = 1200.0 * np.diff(np.log(level))
        own = own[1:]
        season = _calendar(own)
        channels = np.column_stack([inflation, season])
        _add(parts, index, own, channels, inflation, seasonal=True)
        values[index] = (own, inflation)
    return _assemble(
        parts,
        name="n1_inflation",
        title="Inflation, next month, 18 countries",
        channel_names=("inflation", "month_sin", "month_cos"),
        scaled_channels=(True, False, False),
        series_names=chosen,
        train_end="2004-12",
        validation_end="2011-12",
        calendar_static=True,
        values=values,
        target_channel=0,
    )


def _daily_table(data_dir: Path) -> tuple[dict[str, Daily], dict[date, float]]:
    rows = sources.read_checked(sources.DAILY_FILE, data_dir)
    header, body = rows[0], rows[1:]
    days = np.array([np.datetime64(r[0], "D") for r in body])
    out: dict[str, Daily] = {}
    for column, name in enumerate(header[1:], start=1):
        present = np.array([r[column] != "" for r in body])
        simple = np.array([float(r[column]) for r, p in zip(body, present, strict=True) if p])
        out[name] = (days[present], simple / 100.0)
    rf_days, rf = out.pop("rf")
    free = dict(zip(rf_days.astype(object).tolist(), rf.tolist(), strict=True))
    return out, free


def monthly_from_daily(
    days: np.ndarray, simple: np.ndarray, free: Mapping[date, float]
) -> dict[str, np.ndarray]:
    """Per month with at least `MIN_DAYS` days: log realised volatility of the month and of its last
    five days, the absolute last daily log return, the total and the excess simple return
    (percent)."""
    month = days.astype("datetime64[M]")
    logs = np.log1p(simple)
    out: dict[str, list[float]] = {
        k: [] for k in ("log_rv", "log_rv_5", "abs_last", "total", "excess")
    }
    months: list[np.datetime64] = []
    starts = np.flatnonzero(np.concatenate([[True], month[1:] != month[:-1]]))
    for start, stop in zip(starts, [*starts[1:], len(days)], strict=True):
        if stop - start < MIN_DAYS:
            continue
        own = logs[start:stop]
        total = float(np.prod(1.0 + simple[start:stop]) - 1.0)
        rate = [free.get(d, 0.0) for d in days[start:stop].astype(object).tolist()]
        months.append(month[start])
        out["log_rv"].append(0.5 * math.log(max(float(np.sum(own**2)), 1e-12)))
        out["log_rv_5"].append(0.5 * math.log(max(float(np.sum(own[-5:] ** 2)), 1e-12)))
        out["abs_last"].append(100.0 * abs(float(own[-1])))
        out["total"].append(100.0 * total)
        out["excess"].append(100.0 * (total - float(np.prod(1.0 + np.array(rate)) - 1.0)))
    result = {k: np.array(v) for k, v in out.items()}
    result["month"] = np.array(months)
    return result


def market_panel(
    target: Literal["volatility", "return"], data_dir: Path = sources.DATA_DIR
) -> Problem:
    """N2 (volatility) and N3 (excess return): three regions and twelve US industries."""
    table, free = _daily_table(data_dir)
    names = (*sources.REGIONS, *sources.INDUSTRIES)
    volatility = target == "volatility"
    parts, values, daily = _Parts(), {}, {}
    for index, name in enumerate(names):
        days, simple = table[name]
        month = monthly_from_daily(days, simple, free)
        own = month["month"]
        last_return = month["total"] if volatility else month["excess"]
        channels = np.column_stack(
            [month["log_rv"], month["log_rv_5"], month["abs_last"], last_return]
        )
        series = month["log_rv"] if volatility else month["excess"]
        _add(parts, index, own, channels, series, seasonal=False, zero=not volatility)
        values[index] = (own, series)
        daily[index] = (days, np.log1p(simple))
    return _assemble(
        parts,
        name="n2_volatility" if volatility else "n3_return",
        title=(
            "Realised volatility, next month, 15 portfolios"
            if volatility
            else "Excess return, next month, 15 portfolios"
        ),
        channel_names=("log_rv", "log_rv_5d", "abs_last_day", "return"),
        scaled_channels=(True, True, True, True),
        series_names=names,
        train_end="2002-12",
        validation_end="2010-12",
        calendar_static=False,
        values=values,
        target_channel=0 if volatility else 3,
        daily=daily,
    )


def exploratory_problem(name: str) -> Problem:
    """A first-arena problem, with exactly its samples, inputs and split."""
    task = v1.TASK_BUILDERS[name](v1.DATA_DIR)
    split = v1.split_indices(task)
    n, window, c = task.inputs.shape
    decision = np.array([month_index(d) for d in task.decision_months])
    target_month = np.array([month_index(d) for d in task.target_months])
    basic: dict[str, np.ndarray] = {}
    values: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    daily: dict[int, Daily] = {}
    if task.kind == "regression":
        months, series = _exploratory_series(name)
        t = np.searchsorted(months, decision)
        if not np.array_equal(months[t], decision) or not np.allclose(series[t + 1], task.targets):
            raise ValueError(f"{name}: the rebuilt series does not match the task's targets")
        basic = _basic_rules(series, t, seasonal=name == "inflation")
        if name == "market_return":
            basic["zero"] = np.zeros(n)
        values[0] = (months, series)
        if name == "volatility":
            dates, closes = load_daily_closes(v1.DATA_DIR / "kaggle_sp500_spliced_daily_close.csv")
            daily[0] = (
                np.array([np.datetime64(d, "D") for d in dates[1:]]),
                np.diff(np.log(closes)),
            )
    else:
        basic = {"base_rate": np.full(n, float(task.targets[split.train].mean()))}
    channel_names = {
        "recession": ("gdp", "claims", "fed_funds", "m2", "nasdaq"),
        "inflation": ("inflation",),
        "volatility": ("log_rv", "return"),
        "market_return": ("mkt_rf", "smb", "hml", "rf"),
    }[name]
    return Problem(
        name=f"e_{name}",
        title=task.title,
        track="E",
        kind=task.kind,
        channel_names=channel_names,
        scaled_channels=(True,) * c,
        windows=task.inputs.astype(float),
        static=_calendar(target_month) if name == "inflation" else np.zeros((n, 0)),
        target=task.targets.astype(float),
        series=np.zeros(n, dtype=int),
        series_names=("US",),
        decision_month=decision,
        target_month=target_month,
        train=split.train,
        validation=split.validation,
        test=split.test,
        basic=basic,
        lookbacks=tuple(k for k in (3, 6, 12) if k <= window),
        values=values,
        daily=daily,
        target_channel=0 if task.kind == "regression" else None,
    )


def _exploratory_series(name: str) -> tuple[np.ndarray, np.ndarray]:
    """The whole monthly series behind a first-arena forecasting problem."""
    if name == "inflation":
        months, levels = load_cpi_index(v1.DATA_DIR / "kaggle_cpi_index_monthly.csv")
        return (
            np.array([month_index(m) for m in months[1:]]),
            1200.0 * np.diff(np.log(levels)),
        )
    if name == "volatility":
        dates, closes = load_daily_closes(v1.DATA_DIR / "kaggle_sp500_spliced_daily_close.csv")
        months, volatility, _ = v1.monthly_realised_volatility(dates, closes)
        return np.array([month_index(m) for m in months]), volatility
    observations = load_cached_ff3_snapshot(v1.DATA_DIR / "ff3_monthly_snapshot.csv")
    table = {o.observation_at: float(o.value) for o in observations if o.series_id == "FF3_Mkt-RF"}
    ordered = sorted(table)
    return np.array([month_index(m) for m in ordered]), np.array([table[m] for m in ordered])


PANELS = ("n1_inflation", "n2_volatility", "n3_return")
EXPLORATORY = ("e_recession", "e_inflation", "e_volatility", "e_market_return")


def build(name: str) -> Problem:
    if name == "n1_inflation":
        return inflation_panel()
    if name in ("n2_volatility", "n3_return"):
        return market_panel("volatility" if name == "n2_volatility" else "return")
    if name in EXPLORATORY:
        return exploratory_problem(name.removeprefix("e_"))
    raise ValueError(f"unknown problem {name!r}")
