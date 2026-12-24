"""Track T panel T11: credit-card default next month (UCI, Taiwan, April-September 2005).

30,000 card holders, each with six months of repayment status, bill and payment, and a label for
default in October 2005. There is no time order between holders, so the split is stratified at
random (protocol section 2, exceptions; seed 0). Each holder's six months form the window, oldest
first; the fixed facts (credit limit, age, sex, education, marriage) are repeated in every month
because the arena standardises window channels but not static inputs.

Column meanings follow the UCI description: PAY_0 is September's repayment status (PAY_2 August,
..., PAY_6 April; -2 no consumption, -1 paid in full, 0 revolving credit, k >= 1 payment k months
late), BILL_AMT1 September's statement (... BILL_AMT6 April), PAY_AMT1 the amount paid in
September (... PAY_AMT6 April), all in New Taiwan dollars.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path

import numpy as np

from prometheus.arena.v2.problems import Problem
from prometheus.selection.panels.core import (
    DATA,
    Channel,
    DataError,
    Panel,
    Raw,
    Series,
    Timing,
    checked_bytes,
    stratified_split,
    zip_member,
)

CARDS_FILE = "kaggle_credit_card_default.zip"
CARDS_MEMBER = "UCI_Credit_Card.csv"
LABEL = "default.payment.next.month"
STATUS = ("PAY_6", "PAY_5", "PAY_4", "PAY_3", "PAY_2", "PAY_0")
BILLS = tuple(f"BILL_AMT{i}" for i in range(6, 0, -1))
PAYMENTS = tuple(f"PAY_AMT{i}" for i in range(6, 0, -1))
DECISION = np.datetime64("2005-09", "M")
SEED = 0
RATIO_CAP = 5.0
THOUSAND = 1000.0

T11_CHANNELS = (
    Channel(
        "status", "R", "repayment status (-2 no use, -1 paid in full, 0 revolving, k months late)"
    ),
    Channel("bill", "R", "statement amount, thousand NT$"),
    Channel("payment", "R", "amount paid this month, thousand NT$"),
    Channel("limit", "R", "credit limit, thousand NT$"),
    Channel("age", "R", "age in years"),
    Channel("female", "R", "1 for women", False),
    Channel("married", "R", "1 if married", False),
    Channel("single", "R", "1 if single (other statuses are the base)", False),
    Channel("graduate_school", "R", "1 for graduate school", False),
    Channel("university", "R", "1 for university", False),
    Channel("high_school", "R", "1 for high school (other and unknown are the base)", False),
    Channel("utilisation", "E", "statement amount over the credit limit"),
    Channel(
        "payment_ratio",
        "E",
        f"this month's payment over last month's statement (1 when nothing was owed; capped at "
        f"{RATIO_CAP:g})",
    ),
    Channel("months_late", "E", "months so far in the window with a late payment"),
    Channel("status_change", "E", "change of the repayment status since last month"),
    Channel("history_known", "E", "0 in the first month, which has no previous month", False),
)


def read_cards(payload: bytes) -> dict[str, np.ndarray]:
    text = zip_member(payload, CARDS_MEMBER).decode("utf-8")
    rows = list(csv.DictReader(io.StringIO(text)))
    wanted = ("LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE", *STATUS, *BILLS, *PAYMENTS, LABEL)
    if not rows or set(wanted) - set(rows[0]):
        raise DataError(f"{CARDS_MEMBER}: missing columns")
    try:
        table = {name: np.array([float(row[name]) for row in rows]) for name in wanted}
    except ValueError as error:
        raise DataError(f"{CARDS_MEMBER}: a value is not a number") from error
    if not np.isin(table[LABEL], (0.0, 1.0)).all() or np.any(table["LIMIT_BAL"] <= 0):
        raise DataError(f"{CARDS_MEMBER}: labels must be 0/1 and limits positive")
    return table


def windows(table: dict[str, np.ndarray]) -> np.ndarray:
    """(holders, 6 months, channels), oldest month first."""
    n = len(table[LABEL])
    status = np.column_stack([table[c] for c in STATUS])
    bills = np.column_stack([table[c] for c in BILLS]) / THOUSAND
    payments = np.column_stack([table[c] for c in PAYMENTS]) / THOUSAND
    limit = table["LIMIT_BAL"] / THOUSAND

    def fixed(x: np.ndarray) -> np.ndarray:
        result: np.ndarray = np.repeat(x[:, None], 6, axis=1)
        return result

    previous = np.concatenate([np.full((n, 1), np.nan), bills[:, :-1]], axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(previous > 0, payments / previous, 1.0)
    ratio = np.clip(ratio, 0.0, RATIO_CAP)
    known = np.ones((n, 6))
    known[:, 0] = 0.0
    change = np.concatenate([np.zeros((n, 1)), np.diff(status, axis=1)], axis=1)
    channels = [
        status,
        bills,
        payments,
        fixed(limit),
        fixed(table["AGE"]),
        fixed((table["SEX"] == 2).astype(float)),
        fixed((table["MARRIAGE"] == 1).astype(float)),
        fixed((table["MARRIAGE"] == 2).astype(float)),
        fixed((table["EDUCATION"] == 1).astype(float)),
        fixed((table["EDUCATION"] == 2).astype(float)),
        fixed((table["EDUCATION"] == 3).astype(float)),
        bills / limit[:, None],
        np.where(known == 1.0, ratio, 0.0),
        np.cumsum(status >= 1, axis=1).astype(float),
        change,
        known,
    ]
    result: np.ndarray = np.stack(channels, axis=2)
    return result


def build_t11(data_dir: Path = DATA) -> tuple[Panel, Raw]:
    table = read_cards(checked_bytes(CARDS_FILE, data_dir))
    target = table[LABEL]
    n = len(target)
    train, validation, test, split = stratified_split(target, SEED)
    base_rate = float(target[train].mean())
    problem = Problem(
        name="t11_credit_default",
        title="Credit-card default next month (UCI, Taiwan 2005)",
        track="N",
        kind="classification",
        channel_names=tuple(c.name for c in T11_CHANNELS),
        scaled_channels=tuple(c.scaled for c in T11_CHANNELS),
        windows=windows(table),
        static=np.zeros((n, 0)),
        target=target,
        series=np.zeros(n, dtype=int),
        series_names=("TW",),
        decision_month=np.full(n, DECISION),
        target_month=np.full(n, DECISION + np.timedelta64(1, "M")),
        train=train,
        validation=validation,
        test=test,
        basic={
            "base_rate": np.full(n, base_rate),
            "late_last_month": (table["PAY_0"] >= 1).astype(float),
        },
        lookbacks=(3, 6),
    )
    panel = Panel(
        id="T11",
        problem=problem,
        channels=T11_CHANNELS,
        frequency="M",
        split=split,
        sources=(CARDS_FILE,),
        timing=(
            "a cross-section: every holder's window is April-September 2005 and the label is "
            "October 2005, so no input can postdate the label",
            "the base rate is the training part's default rate",
        ),
    )
    return panel, {}


def series_t11(raw: Raw) -> list[Series]:
    """A cross-section has no time series to rebuild at a cut: nothing for the look-ahead check."""
    return []


BUILDERS = {"T11": build_t11}
SERIES = {"T11": series_t11}
TIMINGS: dict[str, dict[str, Timing]] = {"T11": {}}
