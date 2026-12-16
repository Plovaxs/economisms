"""The four problems every arena model is asked to solve.

Each task is a monthly supervised problem with a chronological train / validation / test split and a
sequence of past observations as input, `(samples, window, channels)`. Three rules hold for all:

- an input uses only values dated at or before the decision month;
- a training or validation sample whose *target* month falls in the next period is dropped (purged),
  so no label from a later period is ever fitted;
- standardisation is fitted on the training samples alone.

The data are the repository's committed snapshots (integrity-checked on every read). They are the
latest revisions, not what a forecaster saw at the time; for recession prediction the macro snapshot
already applies fixed publication lags (see its metadata file).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal

import numpy as np

from prometheus.data_ingestion.french_factors import load_cached_ff3_snapshot
from prometheus.data_ingestion.kaggle_cpi_index import load_cpi_index
from prometheus.data_ingestion.kaggle_macro import (
    KAGGLE_SERIES_IDS,
    load_kaggle_us_macro_observations,
)
from prometheus.data_ingestion.kaggle_sp500 import load_daily_closes
from prometheus.recessionnet.dataset import build_recession_dataset
from prometheus.recessionnet.labels import NBER_RECESSIONS

DATA_DIR = Path(__file__).resolve().parents[3] / "data_cache"

Kind = Literal["classification", "regression"]

FF3_SERIES = ("FF3_Mkt-RF", "FF3_SMB", "FF3_HML", "FF3_RF")


@dataclass(frozen=True, slots=True)
class Task:
    name: str
    title: str
    question: str
    kind: Kind
    loss_name: str
    naive_name: str
    decision_months: tuple[date, ...]
    target_months: tuple[date, ...]
    inputs: np.ndarray
    """(samples, window, channels), in the data's own units."""
    targets: np.ndarray
    naive: np.ndarray
    """The naive forecast for each sample, made from the past only. For classification it is filled
    with the training base rate once the split is known."""
    validation_start: date
    test_start: date

    def __post_init__(self) -> None:
        n = len(self.decision_months)
        if len(self.target_months) != n or self.inputs.shape[0] != n:
            raise ValueError(f"{self.name}: months and inputs must align")
        if self.targets.shape != (n,) or self.naive.shape != (n,):
            raise ValueError(f"{self.name}: targets and naive forecasts must align")
        if not (np.isfinite(self.inputs).all() and np.isfinite(self.targets).all()):
            raise ValueError(f"{self.name}: non-finite values")


@dataclass(frozen=True, slots=True)
class Split:
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray


def split_indices(task: Task) -> Split:
    """Chronological split with the purge described in the module docstring."""
    train, validation, test = [], [], []
    for i, (decided, target) in enumerate(
        zip(task.decision_months, task.target_months, strict=True)
    ):
        if decided >= task.test_start:
            test.append(i)
        elif decided >= task.validation_start:
            if target < task.test_start:
                validation.append(i)
        elif target < task.validation_start:
            train.append(i)
    if not (train and validation and test):
        raise ValueError(f"{task.name}: every period needs at least one sample")
    return Split(np.array(train), np.array(validation), np.array(test))


def _windows(values: np.ndarray, window: int) -> np.ndarray:
    """(n - window + 1, window, channels): row k ends at source row k + window - 1."""
    return np.stack([values[i - window + 1 : i + 1] for i in range(window - 1, len(values))])


def recession_task(data_dir: Path = DATA_DIR) -> Task:
    observations = load_kaggle_us_macro_observations(data_dir / "kaggle_us_macro_monthly.csv")
    dataset = build_recession_dataset(
        observations, KAGGLE_SERIES_IDS, NBER_RECESSIONS, window=6, horizon=6
    )
    n = len(dataset.decision_months)
    inputs = dataset.features.reshape(n, dataset.window, len(dataset.series_ids))
    return Task(
        name="recession",
        title="Recession, six months ahead",
        question="Will the US be in an NBER recession six months from now?",
        kind="classification",
        loss_name="Brier score",
        naive_name="training base rate",
        decision_months=dataset.decision_months,
        target_months=dataset.target_months,
        inputs=inputs,
        targets=dataset.labels,
        naive=np.zeros(n),
        validation_start=date(2001, 1, 1),
        test_start=date(2008, 1, 1),
    )


def _forecast_task(
    *,
    name: str,
    title: str,
    question: str,
    naive_name: str,
    months: tuple[date, ...],
    channels: np.ndarray,
    target_series: np.ndarray,
    naive_series: np.ndarray,
    window: int,
    validation_start: date,
    test_start: date,
) -> Task:
    """One month ahead: inputs end at month t, the target and the month are t + 1."""
    inputs = _windows(channels, window)[:-1]
    decided = months[window - 1 : -1]
    return Task(
        name=name,
        title=title,
        question=question,
        kind="regression",
        loss_name="mean squared error",
        naive_name=naive_name,
        decision_months=tuple(decided),
        target_months=tuple(months[window:]),
        inputs=inputs,
        targets=target_series[window:].astype(float),
        naive=naive_series[window - 1 : -1].astype(float),
        validation_start=validation_start,
        test_start=test_start,
    )


def inflation_task(data_dir: Path = DATA_DIR) -> Task:
    months, levels = load_cpi_index(data_dir / "kaggle_cpi_index_monthly.csv")
    inflation = 1200.0 * np.diff(np.log(levels))
    mean12 = np.array([inflation[max(0, i - 11) : i + 1].mean() for i in range(len(inflation))])
    return _forecast_task(
        name="inflation",
        title="Inflation, next month",
        question="What will next month's annualised CPI inflation be?",
        naive_name="mean of the last 12 months",
        months=months[1:],
        channels=inflation[:, None],
        target_series=inflation,
        naive_series=mean12,
        window=12,
        validation_start=date(1995, 1, 1),
        test_start=date(2005, 1, 1),
    )


def monthly_realised_volatility(
    dates: tuple[date, ...], closes: np.ndarray, *, min_days: int = 15
) -> tuple[tuple[date, ...], np.ndarray, np.ndarray]:
    """(month, log realised volatility, log return) for every month with at least `min_days` daily
    returns. A month is the first day of that month; partial first and last months drop out."""
    returns = np.diff(np.log(closes))
    keys = [(d.year, d.month) for d in dates[1:]]
    by_month: dict[tuple[int, int], list[float]] = {}
    for key, value in zip(keys, returns.tolist(), strict=True):
        by_month.setdefault(key, []).append(value)
    months, volatility, monthly_return = [], [], []
    for (year, month), values in sorted(by_month.items()):
        squares = sum(v * v for v in values)
        if len(values) < min_days or squares <= 0.0:
            continue
        months.append(date(year, month, 1))
        volatility.append(0.5 * math.log(squares))
        monthly_return.append(sum(values))
    return tuple(months), np.array(volatility), np.array(monthly_return)


def volatility_task(data_dir: Path = DATA_DIR) -> Task:
    dates, closes = load_daily_closes(data_dir / "kaggle_sp500_spliced_daily_close.csv")
    months, volatility, returns = monthly_realised_volatility(dates, closes)
    return _forecast_task(
        name="volatility",
        title="S&P 500 volatility, next month",
        question="How volatile will the S&P 500 be next month (log realised volatility)?",
        naive_name="last month's value",
        months=months,
        channels=np.column_stack([volatility, returns]),
        target_series=volatility,
        naive_series=volatility,
        window=12,
        validation_start=date(1980, 1, 1),
        test_start=date(2000, 1, 1),
    )


def market_return_task(data_dir: Path = DATA_DIR) -> Task:
    observations = load_cached_ff3_snapshot(data_dir / "ff3_monthly_snapshot.csv")
    table: dict[date, dict[str, float]] = {}
    for observation in observations:
        table.setdefault(observation.observation_at, {})[observation.series_id] = float(
            observation.value
        )
    months = tuple(sorted(table))
    channels = np.array([[table[m][series] for series in FF3_SERIES] for m in months])
    excess = channels[:, 0]
    expanding_mean = np.cumsum(excess) / np.arange(1, len(excess) + 1)
    return _forecast_task(
        name="market_return",
        title="Stock market excess return, next month",
        question="What will the US market's return over the risk-free rate be next month?",
        naive_name="average of all past months",
        months=months,
        channels=channels,
        target_series=excess,
        naive_series=expanding_mean,
        window=12,
        validation_start=date(1980, 1, 1),
        test_start=date(2000, 1, 1),
    )


TASK_BUILDERS: dict[str, Callable[[Path], Task]] = {
    "recession": recession_task,
    "inflation": inflation_task,
    "volatility": volatility_task,
    "market_return": market_return_task,
}
