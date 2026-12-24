"""Track T panels T13 (US bank failures) and T18 (US recessions).

T13 counts FDIC failures per quarter (the BankFind API: every failure and assistance transaction
since 1934; assistance is not a failure) and forecasts next quarter's count. The arena has no
count kind while Track L runs, so the panel is a regression on the count; the Poisson deviance of
section 5 is computed from its forecasts when the arena gains a count kind.

T18 forecasts whether next month is a recession month (NBER, `recessionnet.labels`). NBER dates
are announced months, and troughs more than a year, after the fact: no input reads a label, the
basic rules read the label of 24 months earlier, and a month counts as expansion only once 12
months have passed after it without an announced peak. The panel starts in 1962-01, the first
month of the 10-year Treasury yield; earlier months would have no rate or unemployment input.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import date
from pathlib import Path

import numpy as np

from prometheus.recessionnet.labels import is_recession_month
from prometheus.selection import regimes
from prometheus.selection.panels import theory
from prometheus.selection.panels.core import (
    DATA,
    Channel,
    DataError,
    Panel,
    Raw,
    Series,
    Timing,
    assemble,
    checked_bytes,
    on_grid,
)
from prometheus.selection.panels.macro import UNEMPLOYMENT_FILE, read_oecd
from prometheus.selection.panels.rates import H15_FILE, last_whole_month, read_h15

FDIC_FILE = "fdic_failures_1934_present.json"
TEN_YEAR = "RIFLGFCY10_N.B"
BILL = "RIFSGFSM03_N.B"
FUNDS = "RIFSPFF_N.B"
# Three-month financial commercial paper: the discontinued 'placed directly' series to 1996, the
# AA-rated series from 1997 (when it starts); both against the three-month bill.
PAPER_OLD = "H0.RIFSPPFM03_N.B"
PAPER_NEW = "RIFSPPFAAD90_N.B"
PAPER_SWITCH = np.datetime64("1997-01", "M")
_EMPTY = (np.array([], dtype="datetime64[M]"), np.array([], dtype=float))


# ---------------------------------------------------------------- shared rate inputs


def _rates(data_dir: Path, wanted: Mapping[str, str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    end = last_whole_month(H15_FILE)
    found = read_h15(checked_bytes(H15_FILE, data_dir), wanted)
    return {k: (p[p <= end], v[p <= end]) for k, (p, v) in found.items()}


def _unemployment(data_dir: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    une = read_oecd(checked_bytes(UNEMPLOYMENT_FILE, data_dir), {"ADJUSTMENT": "Y"})
    return {k: v for k, v in une.items() if k == "USA"}


def _monthly(raw: Raw, source: str, entity: str) -> tuple[np.ndarray, np.ndarray]:
    found = raw[source].get(entity)
    if found is None or not len(found[0]):
        return _EMPTY
    return on_grid(found[0], found[1], 1)


def _lagged(source: tuple[np.ndarray, np.ndarray], periods: np.ndarray) -> np.ndarray:
    """Last month's value, read in this month (NaN where there is none)."""
    return theory.same_period((source[0] + np.timedelta64(1, "M"), source[1]), periods)


# ---------------------------------------------------------------- T13


def read_failures(payload: bytes) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The BankFind answer -> failures and assistance transactions per quarter (first month),
    with zero for quarters without one, from the first to the last listed quarter (`raw_t13`
    carries the zeros on to the last whole quarter)."""
    rows = [entry["data"] for entry in json.loads(payload)["data"]]
    if not rows:
        raise DataError("the FDIC answer lists no transaction")
    months, kinds = [], []
    for row in rows:
        m, d, y = (int(part) for part in str(row["FAILDATE"]).split("/"))
        months.append(np.datetime64(f"{y}-{m - (m - 1) % 3:02d}", "M"))
        kinds.append(str(row.get("RESTYPE", "")).upper())
    if set(kinds) - {"FAILURE", "ASSISTANCE"}:
        raise DataError(f"unknown FDIC transaction types: {sorted(set(kinds))}")
    quarters = np.array(months, dtype="datetime64[M]")
    step = np.timedelta64(3, "M")
    grid = np.arange(quarters.min(), quarters.max() + step, step)
    out = {}
    for kind, name in (("FAILURE", "failures"), ("ASSISTANCE", "assistance")):
        chosen = quarters[np.array(kinds) == kind]
        counts = np.array([np.sum(chosen == q) for q in grid], dtype=float)
        out[name] = (grid, counts)
    return out


def _extend(
    counts: dict[str, tuple[np.ndarray, np.ndarray]], through: np.datetime64
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Quarterly counts carried to `through` with zeros (quiet quarters after the last listed
    transaction; the answer lists everything up to the download)."""
    step = np.timedelta64(3, "M")
    out = {}
    for name, (quarters, values) in counts.items():
        extra = np.arange(quarters[-1] + step, through + step, step)
        out[name] = (
            np.concatenate([quarters, extra]),
            np.concatenate([values, np.zeros(len(extra))]),
        )
    return out


T13_TIMING = {
    "fdic": Timing("Q"),
    "rates": Timing("M"),
    "une": Timing("M", 1),
}
T13_CHANNELS = (
    Channel("count", "R", "bank failures this quarter (the target's past)"),
    Channel("log_count", "R", "log(1 + failures this quarter)"),
    Channel("mean_4", "E", "mean failures over the last four quarters (lagged failure counts)"),
    Channel("term_spread", "E", "10-year Treasury minus 3-month bill, last month of the quarter"),
    Channel("spread_known", "E", "1 where both yields exist", False),
    Channel(
        "sahm",
        "E",
        "Sahm indicator (3-month mean unemployment minus its 12-month low), from the last "
        "unemployment rate published in the quarter (recession indicator; NBER dates are known "
        "too late)",
    ),
    Channel("sahm_known", "E", "1 where the Sahm indicator exists", False),
)


def raw_t13(data_dir: Path = DATA) -> Raw:
    end = last_whole_month(FDIC_FILE)
    position = int(end.astype(int)) % 3  # 0, 1, 2: first, second, last month of its quarter
    quarter = end - np.timedelta64(position, "M")
    last_quarter = quarter if position == 2 else quarter - np.timedelta64(3, "M")
    failures = read_failures(checked_bytes(FDIC_FILE, data_dir))
    keep = failures["failures"][0] <= last_quarter  # drops the unfinished quarter
    failures = _extend({k: (p[keep], v[keep]) for k, (p, v) in failures.items()}, last_quarter)
    rates = _rates(data_dir, {TEN_YEAR: "last", BILL: "last"})
    return {
        "fdic": failures,
        "rates": {"10y": rates[TEN_YEAR], "3m": rates[BILL]},
        "une": _unemployment(data_dir),
    }


def _quarter_end_values(monthly: tuple[np.ndarray, np.ndarray], quarters: np.ndarray) -> np.ndarray:
    """The value of each quarter's last month."""
    return theory.same_period(monthly, quarters + np.timedelta64(2, "M"))


def series_t13(raw: Raw) -> list[Series]:
    quarters, count = raw["fdic"]["failures"]
    if len(quarters) < 2:
        return []
    ten = _monthly(raw, "rates", "10y")
    bill = _monthly(raw, "rates", "3m")
    spread_m = (ten[0], ten[1] - theory.same_period(bill, ten[0])) if len(ten[0]) else _EMPTY
    spread, spread_known = theory.with_flag(_quarter_end_values(spread_m, quarters))
    p_u, u = _monthly(raw, "une", "USA")
    sahm_m = (p_u + np.timedelta64(1, "M"), theory.sahm(u)) if len(u) else _EMPTY
    sahm, sahm_known = theory.with_flag(_quarter_end_values(sahm_m, quarters))
    columns = [
        count,
        np.log1p(count),
        theory.rolling_mean(count, 4),
        spread,
        spread_known,
        sahm,
        sahm_known,
    ]
    return [Series("US", quarters, np.column_stack(columns), count)]


def build_t13(data_dir: Path = DATA) -> tuple[Panel, Raw]:
    raw = raw_t13(data_dir)
    panel = assemble(
        panel_id="T13",
        name="t13_bank_failures",
        title="US bank failures, next quarter's count (FDIC BankFind, failures only)",
        frequency="Q",
        series=series_t13(raw),
        channels=T13_CHANNELS,
        target_channel=0,
        sources=(FDIC_FILE, H15_FILE, UNEMPLOYMENT_FILE),
        omitted_inputs={
            "credit growth": "no quarterly US credit series in the sources (the JST annual "
            "series is read when T09 is built; it is added only if it never changes samples)",
        },
        timing=(
            "a quarter's failures are known at its end, when the next quarter is forecast",
            "the term spread is the quarter's last month-end; the Sahm indicator is computed from "
            "unemployment published by the quarter's end (its second month)",
            "the last quarter used is the last whole quarter before the download",
            "a count: scored as a regression until the arena has a count kind (Poisson deviance "
            "then)",
        ),
    )
    return panel, raw


# ---------------------------------------------------------------- T18


T18_START = np.datetime64("1962-01", "M")
LABEL_LAG = 24
LABEL_SETTLES = 12
MS_MINIMUM = 120
T18_TIMING = {
    "rates": Timing("M"),
    "une": Timing("M", 1),
    "label": Timing("M", LABEL_LAG),
}
T18_CHANNELS = (
    Channel("unemployment_change", "R", "last month's change of the unemployment rate"),
    Channel("funds_change", "R", "change of the average effective federal funds rate this month"),
    Channel("ten_year_change", "R", "change of the month-end 10-year yield this month"),
    Channel("unemployment_known", "R", "1 where the unemployment change exists", False),
    Channel("rates_known", "R", "1 where the three rates exist", False),
    Channel("term_spread", "E", "10-year Treasury minus 3-month bill, month end"),
    Channel("inverted", "E", "1 if the term spread is negative (yield-curve inversion)", False),
    Channel("sahm", "E", "Sahm indicator from last month's unemployment rate"),
    Channel(
        "credit_spread",
        "E",
        "3-month financial commercial paper minus 3-month bill, month end (paper placed directly "
        "to 1996, AA-rated from 1997)",
    ),
    Channel("credit_known", "E", "1 where the commercial paper rate exists", False),
    Channel(
        "ms_stress",
        "E",
        "filtered probability of the high-variance regime of a two-regime Markov-switching "
        "AR(1) on monthly unemployment changes, refitted each January on the data published by "
        "then (one-sided)",
    ),
    Channel("ms_known", "E", "1 where the Markov-switching probability exists", False),
)


def raw_t18(data_dir: Path = DATA) -> Raw:
    end = last_whole_month(H15_FILE)
    rates = _rates(
        data_dir,
        {TEN_YEAR: "last", BILL: "last", FUNDS: "mean", PAPER_OLD: "last", PAPER_NEW: "last"},
    )
    old, new = rates[PAPER_OLD], rates[PAPER_NEW]
    paper = (
        np.concatenate([old[0][old[0] < PAPER_SWITCH], new[0][new[0] >= PAPER_SWITCH]]),
        np.concatenate([old[1][old[0] < PAPER_SWITCH], new[1][new[0] >= PAPER_SWITCH]]),
    )
    settled = end - np.timedelta64(LABEL_SETTLES, "M")
    months = np.arange(T18_START, settled + np.timedelta64(1, "M"))
    labels = np.array(
        [float(is_recession_month(date(int(str(m)[:4]), int(str(m)[5:7]), 1))) for m in months]
    )
    return {
        "rates": {"10y": rates[TEN_YEAR], "3m": rates[BILL], "ffr": rates[FUNDS], "cp": paper},
        "une": _unemployment(data_dir),
        "label": {"nber": (months, labels)},
    }


_MS_CACHE: dict[bytes, regimes.Params | None] = {}


def _ms_params(history: np.ndarray) -> regimes.Params | None:
    key = history.tobytes()
    if key not in _MS_CACHE:
        try:
            _MS_CACHE[key] = regimes.fit(history, 1).params
        except regimes.RegimeError:
            _MS_CACHE[key] = None
    return _MS_CACHE[key]


def ms_stress(changes: np.ndarray, periods: np.ndarray) -> np.ndarray:
    """Pr(high-variance regime) for each month, filtered with parameters fitted on the months
    before the month's January; NaN until `MS_MINIMUM` months are known."""
    out = np.full(len(changes), np.nan)
    years = periods.astype("datetime64[Y]").astype(int)
    for year in np.unique(years):
        start = int(np.searchsorted(years, year))
        stop = int(np.searchsorted(years, year, side="right"))
        history = changes[:start]
        if np.sum(np.isfinite(history)) < MS_MINIMUM:
            continue
        params = _ms_params(history)
        if params is not None:
            out[start:stop] = regimes.run_filter(params, changes[:stop]).stress[start:stop]
    return out


def series_t18(raw: Raw) -> list[Series]:
    months, labels = raw["label"]["nber"]
    if len(months) < 2:
        return []
    ten = _monthly(raw, "rates", "10y")
    bill = _monthly(raw, "rates", "3m")
    funds = _monthly(raw, "rates", "ffr")
    paper = _monthly(raw, "rates", "cp")
    p_u, u = _monthly(raw, "une", "USA")
    ten_m = theory.same_period(ten, months)
    bill_m = theory.same_period(bill, months)
    funds_m = theory.same_period(funds, months)
    rates_known = np.isfinite(ten_m + bill_m + funds_m) & np.isfinite(
        theory.same_period((ten[0] + np.timedelta64(1, "M"), ten[1]), months)
        + theory.same_period((funds[0] + np.timedelta64(1, "M"), funds[1]), months)
    )
    ten_change = ten_m - theory.same_period((ten[0] + np.timedelta64(1, "M"), ten[1]), months)
    funds_change = funds_m - theory.same_period(
        (funds[0] + np.timedelta64(1, "M"), funds[1]), months
    )
    spread = ten_m - bill_m
    u_change = (
        _lagged((p_u, theory.change(u, 1)), months) if len(u) else np.full(len(months), np.nan)
    )
    sahm = _lagged((p_u, theory.sahm(u)), months) if len(u) else np.full(len(months), np.nan)
    credit, credit_known = theory.with_flag(theory.same_period(paper, months) - bill_m)
    if len(u):
        published = theory.same_period((p_u + np.timedelta64(1, "M"), theory.change(u, 1)), months)
        stress, stress_known = theory.with_flag(ms_stress(published, months))
    else:
        stress, stress_known = np.zeros(len(months)), np.zeros(len(months))
    u_known = np.isfinite(u_change) & np.isfinite(sahm)

    def flagged(x: np.ndarray, known: np.ndarray) -> np.ndarray:
        return np.where(known, x, 0.0)

    columns = [
        flagged(u_change, u_known),
        flagged(funds_change, rates_known),
        flagged(ten_change, rates_known),
        u_known.astype(float),
        rates_known.astype(float),
        flagged(spread, rates_known),
        flagged((spread < 0).astype(float), rates_known),
        flagged(sahm, u_known),
        credit,
        credit_known,
        stress,
        stress_known,
    ]
    return [Series("US", months, np.column_stack(columns), labels)]


def build_t18(data_dir: Path = DATA) -> tuple[Panel, Raw]:
    raw = raw_t18(data_dir)
    panel = assemble(
        panel_id="T18",
        name="t18_recession",
        title="US recession next month (NBER business-cycle dates)",
        frequency="M",
        series=series_t18(raw),
        channels=T18_CHANNELS,
        target_channel=None,
        kind="classification",
        label_lag=LABEL_LAG,
        sources=(H15_FILE, UNEMPLOYMENT_FILE, "src/prometheus/recessionnet/labels.py"),
        zero=True,
        timing=(
            "rates of a month are known at its end; unemployment is last month's",
            f"the basic rules read the NBER label of {LABEL_LAG} months earlier: peaks have been "
            "announced up to 12 months, troughs up to 21 months after the fact",
            f"labels end {LABEL_SETTLES} months before the data do: a month counts as expansion "
            "only once that long has passed without an announced peak",
            "the Markov-switching probability is refitted each January on unemployment changes "
            "published by then, and filtered forward with those parameters",
            "the panel starts in 1962-01, the first month of the 10-year yield",
        ),
    )
    return panel, raw


BUILDERS = {"T13": build_t13, "T18": build_t18}
SERIES = {"T13": series_t13, "T18": series_t18}
TIMINGS = {"T13": T13_TIMING, "T18": T18_TIMING}
