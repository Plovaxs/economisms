"""Track T panels T04 (exchange rates), T05 (exchange-rate volatility) and T06 (commodities).

T04 and T05 read the Federal Reserve H.10 daily rates (a Kaggle mirror, every currency in units
per US dollar). Daily rates become monthly series inside the reader, each month from its own days
only: the month-end rate, the month's realised volatility and the HAR terms (last week, last
day). Interest rates and consumer prices for carry and purchasing power parity come from OECD
files that stop at 2020-12, after the rates' last month.

T06 reads the World Bank Pink Sheet (monthly average prices) and keeps the commodities with every
month of the file. The same commodities give T01 its upstream commodity inputs.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Mapping
from pathlib import Path

import numpy as np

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
    ordered,
    period,
    zip_member,
)
from prometheus.selection.panels.macro import read_oecd

FX_FILE = "kaggle_fx_per_dollar_2000_2019.zip"
FX_MEMBER = "Foreign_Exchange_Rates.csv"
CPI_FILE = "oecd_cpi_monthly_to_2020.csv"
RATES_FILE = "oecd_short_rates_monthly_to_2020.csv"
PINK_FILE = "kaggle_pink_sheet_monthly.zip"
PINK_MEMBER = "prices_monthly.csv"

FX_CURRENCIES: Mapping[str, tuple[str, str]] = {
    "AUSTRALIA": ("AUD", "AUS"),
    "EURO AREA": ("EUR", "EA20"),
    "NEW ZEALAND": ("NZD", "NZL"),
    "UNITED KINGDOM": ("GBP", "GBR"),
    "BRAZIL": ("BRL", "BRA"),
    "CANADA": ("CAD", "CAN"),
    "CHINA": ("CNY", "CHN"),
    "HONG KONG": ("HKD", "HKG"),
    "INDIA": ("INR", "IND"),
    "KOREA": ("KRW", "KOR"),
    "MEXICO": ("MXN", "MEX"),
    "SOUTH AFRICA": ("ZAR", "ZAF"),
    "SINGAPORE": ("SGD", "SGP"),
    "DENMARK": ("DKK", "DNK"),
    "JAPAN": ("JPY", "JPN"),
    "MALAYSIA": ("MYR", "MYS"),
    "NORWAY": ("NOK", "NOR"),
    "SWEDEN": ("SEK", "SWE"),
    "SRI LANKA": ("LKR", "LKA"),
    "SWITZERLAND": ("CHF", "CHE"),
    "TAIWAN": ("TWD", "TWN"),
    "THAILAND": ("THB", "THA"),
}
"""Column prefix in the H.10 file -> (currency, the OECD area whose rate and prices it uses). The
euro uses the euro area's series."""
COUNTRY = dict(FX_CURRENCIES.values())
UNITED_STATES = "USA"
PEGGED = {
    "HKD": "a hard peg to the US dollar for the whole sample (Linked Exchange Rate System since "
    "1983): the target is set by policy",
}
MIN_RETURNS = 15
"""A month's realised volatility needs this many daily returns."""
TRADING_DAYS = 21
"""Daily and weekly HAR terms are scaled to a month of this many trading days."""
DAY_FLOOR = 1e-3
"""Smallest absolute daily return (percent) in the daily HAR term, so its log is finite."""
PPP_MONTHS = 60
"""The purchasing-power-parity gap is the real rate minus its mean over this many months."""

PINK_GROUPS_T01: Mapping[str, tuple[str, ...]] = {
    "food": ("grains", "oils_meals", "other_food", "beverages"),
    "energy": ("energy",),
    "metals": ("base_metals",),
}
"""Pink Sheet groups behind T01's upstream inputs: farm products, fuels and metals."""


# ---------------------------------------------------------------- readers


def read_fx(payload: bytes) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The H.10 file -> currency -> (days, units per dollar); 'ND' and blanks are missing."""
    rows = list(csv.reader(io.StringIO(payload.decode("utf-8-sig"))))
    header = rows[0]
    if "Time Serie" not in header:
        raise DataError("the rates file has no date column")
    date_column = header.index("Time Serie")
    columns = {}
    for j, name in enumerate(header):
        prefix = name.split(" - ")[0].strip()
        if prefix in FX_CURRENCIES:
            columns[FX_CURRENCIES[prefix][0]] = j
    lacking = sorted({code for code, _ in FX_CURRENCIES.values()} - set(columns))
    if lacking:
        raise DataError(f"the rates file lacks {lacking}")
    body = [r for r in rows[1:] if r and r[date_column]]
    days = np.array([np.datetime64(r[date_column], "D") for r in body])
    if len(days) > 1 and np.any(np.diff(days) <= np.timedelta64(0, "D")):
        raise DataError("the rates file's dates are not increasing")
    out = {}
    for code, j in sorted(columns.items()):
        values = np.array(
            [float(r[j]) if r[j] not in ("", "ND") else np.nan for r in body], dtype=float
        )
        values[values <= 0] = np.nan
        out[code] = (days, values)
    return out


def fx_months(days: np.ndarray, levels: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Daily rates -> monthly series, each month from its own days only.

    `level` is the month's last rate; `log_rv` is log sqrt(sum of squared daily log returns, in
    percent) when the month has at least `MIN_RETURNS` returns; `log_rv_week` and `log_rv_day` use
    the month's last 5 returns and its last return, scaled to `TRADING_DAYS`. A daily return
    belongs to the month of its second day.
    """
    good = np.isfinite(levels)
    days, levels = days[good], levels[good]
    names = ("level", "log_rv", "log_rv_week", "log_rv_day")
    if len(days) < 2:
        empty = np.array([], dtype="datetime64[M]")
        return {n: (empty, np.array([])) for n in names}
    returns = 100.0 * np.diff(np.log(levels))
    return_months = days[1:].astype("datetime64[M]")
    level_months = days.astype("datetime64[M]")
    months = np.unique(level_months)
    out: dict[str, list[float]] = {n: [] for n in names}
    for month in months:
        out["level"].append(float(levels[level_months == month][-1]))
        own = returns[return_months == month]
        squares = own**2
        rv = np.sqrt(squares.sum()) if len(own) >= MIN_RETURNS else np.nan
        week = np.sqrt(squares[-5:].mean() * TRADING_DAYS) if len(own) >= 5 else np.nan
        day = np.sqrt(max(float(squares[-1]), DAY_FLOOR**2) * TRADING_DAYS) if len(own) else np.nan
        with np.errstate(divide="ignore"):
            out["log_rv"].append(float(np.log(rv)))
            out["log_rv_week"].append(float(np.log(week)))
            out["log_rv_day"].append(float(np.log(day)))
    return {n: (months, np.array(v, dtype=float)) for n, v in out.items()}


def read_pink(payload: bytes) -> dict[str, tuple[str, np.ndarray, np.ndarray]]:
    """Pink Sheet monthly prices -> commodity -> (group, months, prices), for the commodities
    with a positive price in every month from the file's first month to its last."""
    rows = list(csv.DictReader(io.StringIO(payload.decode("utf-8-sig"))))
    if not rows:
        raise DataError("the Pink Sheet file is empty")
    pairs: dict[str, list[tuple[np.datetime64, float]]] = {}
    groups: dict[str, str] = {}
    for row in rows:
        value = row["price"].strip()
        price = float(value) if value else float("nan")
        pairs.setdefault(row["commodity_id"], []).append((period(row["month"][:7]), price))
        groups[row["commodity_id"]] = row["group"]
    first = min(p for items in pairs.values() for p, _ in items)
    last = max(p for items in pairs.values() for p, _ in items)
    months = int((last - first).astype(int)) + 1
    out = {}
    for commodity, items in sorted(pairs.items()):
        try:
            periods, prices = ordered(items)
        except DataError as error:
            raise DataError(f"{commodity}: {error}") from error
        full = (
            len(periods) == months
            and periods[0] == first
            and bool(np.all(np.isfinite(prices) & (prices > 0)))
        )
        if full:
            out[commodity] = (groups[commodity], periods, prices)
    return out


def pink_prices(data_dir: Path) -> dict[str, tuple[str, np.ndarray, np.ndarray]]:
    return read_pink(zip_member(checked_bytes(PINK_FILE, data_dir), PINK_MEMBER))


def commodity_group_moves(
    pink: Mapping[str, tuple[str, np.ndarray, np.ndarray]],
    groups: Mapping[str, tuple[str, ...]] = PINK_GROUPS_T01,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per named group, the monthly mean of its commodities' 100 x log price changes."""
    out = {}
    for name, members in groups.items():
        parts = {
            c: (p[1:], 100.0 * np.diff(np.log(v))) for c, (g, p, v) in pink.items() if g in members
        }
        out[name] = theory.cross_section(parts)
    return out


# ---------------------------------------------------------------- T04 and T05


FX_TIMING = {
    "level": Timing("M"),
    "log_rv": Timing("M"),
    "log_rv_week": Timing("M"),
    "log_rv_day": Timing("M"),
    "rate": Timing("M"),
    "cpi": Timing("M", 1),
}
"""Rates and their monthly aggregates are known at the month's end, and so is the month's mean
3-month interbank rate; a month's consumer prices are published during the next month."""


def raw_fx(data_dir: Path = DATA) -> Raw:
    daily = read_fx(zip_member(checked_bytes(FX_FILE, data_dir), FX_MEMBER))
    monthly = {code: fx_months(days, values) for code, (days, values) in daily.items()}
    raw: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {
        name: {code: parts[name] for code, parts in monthly.items()}
        for name in ("level", "log_rv", "log_rv_week", "log_rv_day")
    }
    raw["rate"] = read_oecd(checked_bytes(RATES_FILE, data_dir), {"MEASURE": "IR3TIB"})
    raw["cpi"] = read_oecd(
        checked_bytes(CPI_FILE, data_dir), {"MEASURE": "CPI", "EXPENDITURE": "_T"}
    )
    return raw


def _latest(raw: Raw, source: str, area: str, periods: np.ndarray) -> np.ndarray:
    """The latest value of `source` for `area` published by each period's end; NaN before any."""
    if area not in raw[source]:
        return np.full(len(periods), np.nan)
    value, known = theory.available_at(*raw[source][area], FX_TIMING[source], periods)
    return np.where(known > 0, value, np.nan)


def _carry(raw: Raw, area: str, periods: np.ndarray) -> np.ndarray:
    """Uncovered interest parity: the 3-month rate differential to the US, percent per month."""
    own = _latest(raw, "rate", area, periods)
    home = _latest(raw, "rate", UNITED_STATES, periods)
    out: np.ndarray = (own - home) / 12.0
    return out


def _ppp_gap(raw: Raw, area: str, periods: np.ndarray, log_level: np.ndarray) -> np.ndarray:
    """100 x log real rate (units per dollar times US over foreign prices, latest published
    prices) minus its mean over the last `PPP_MONTHS` months."""
    with np.errstate(divide="ignore", invalid="ignore"):
        own = np.log(_latest(raw, "cpi", area, periods))
        home = np.log(_latest(raw, "cpi", UNITED_STATES, periods))
    real = 100.0 * (log_level - own + home)
    return theory.gap_to_mean(real, PPP_MONTHS)


def _fx_parts(raw: Raw, code: str) -> dict[str, np.ndarray]:
    periods, level = on_grid(*raw["level"][code], 1)
    logs = np.log(level)
    parts = {"periods": periods, "logs": logs, "dlog": 100.0 * theory.change(logs, 1)}
    for name in ("log_rv", "log_rv_week", "log_rv_day"):
        parts[name] = theory.same_period(raw[name][code], periods)
    return parts


def _floating(raw: Raw) -> list[str]:
    return [c for c in sorted(raw["level"]) if c not in PEGGED and len(raw["level"][c][0]) > 1]


T04_CHANNELS = (
    Channel("dlog", "R", "100 x log change of units per dollar this month (the target's past)"),
    Channel("dlog_3", "E", "100 x log change over 3 months (momentum)"),
    Channel("dlog_12", "E", "100 x log change over 12 months (momentum)"),
    Channel("dollar", "E", "the dollar's broad move: mean log change over the panel's currencies"),
    Channel("carry", "E", "3-month interbank rate minus the US rate, percent per month (UIP)"),
    Channel("carry_known", "E", "1 where both rates exist", False),
    Channel("ppp_gap", "E", "100 x log real rate minus its 60-month mean (PPP deviation)"),
    Channel(
        "ppp_known", "E", "1 where both price indices and 60 months of the real rate exist", False
    ),
)


def series_t04(raw: Raw) -> list[Series]:
    codes = _floating(raw)
    parts = {c: _fx_parts(raw, c) for c in codes}
    dollar = theory.cross_section({c: (p["periods"], p["dlog"]) for c, p in parts.items()})
    out = []
    for code in codes:
        own = parts[code]
        periods, logs, dlog = own["periods"], own["logs"], own["dlog"]
        carry, carry_known = theory.with_flag(_carry(raw, COUNTRY[code], periods))
        ppp, ppp_known = theory.with_flag(_ppp_gap(raw, COUNTRY[code], periods, logs))
        columns = [
            dlog,
            100.0 * theory.change(logs, 3),
            100.0 * theory.change(logs, 12),
            theory.same_period(dollar, periods),
            carry,
            carry_known,
            ppp,
            ppp_known,
        ]
        out.append(Series(code, periods, np.column_stack(columns), dlog))
    return out


def _fx_omitted(raw: Raw, codes: list[str]) -> dict[str, str]:
    no_rate = [c for c in codes if COUNTRY[c] not in raw["rate"]]
    no_cpi = [c for c in codes if COUNTRY[c] not in raw["cpi"]]
    out = {}
    if no_rate:
        out[f"carry for {', '.join(no_rate)}"] = (
            "no 3-month interbank rate for the country in the OECD file; the input is zero with "
            "carry_known = 0"
        )
    if no_cpi:
        out[f"PPP gap for {', '.join(no_cpi)}"] = (
            "no monthly consumer price index for the country in the OECD file; the input is "
            "zero with ppp_known = 0"
        )
    return out


FX_TIMING_NOTES = (
    "the forecast for month t+1 is made at the end of month t, when its daily rates are known",
    "a month's consumer prices are used from the next month (published during it); a month's "
    "mean 3-month rate is used in that month",
)


def build_t04(data_dir: Path = DATA) -> tuple[Panel, Raw]:
    raw = raw_fx(data_dir)
    codes = _floating(raw)
    panel = assemble(
        panel_id="T04",
        name="t04_fx",
        title="Exchange rates, next month's log change of units per US dollar (H.10)",
        frequency="M",
        series=series_t04(raw),
        channels=T04_CHANNELS,
        target_channel=0,
        sources=(FX_FILE, RATES_FILE, CPI_FILE),
        zero=True,
        excluded=dict(PEGGED),
        omitted_inputs=_fx_omitted(raw, codes),
        timing=FX_TIMING_NOTES,
    )
    return panel, raw


T05_CHANNELS = (
    Channel("log_rv", "R", "log realised volatility this month (the target's own past)"),
    Channel(
        "log_rv_week", "E", "log volatility of the month's last 5 returns, monthly scale (HAR)"
    ),
    Channel("log_rv_day", "E", "log of the month's last absolute return, monthly scale (HAR)"),
    Channel("rv_mean_3", "E", "mean log realised volatility over 3 months (HAR)"),
    Channel("abs_dlog", "E", "absolute 100 x log change of the rate this month"),
    Channel("dollar_rv", "E", "mean log realised volatility over the panel's currencies"),
    Channel("carry", "E", "3-month interbank rate minus the US rate, percent per month"),
    Channel("carry_known", "E", "1 where both rates exist", False),
)


def series_t05(raw: Raw) -> list[Series]:
    codes = _floating(raw)
    parts = {c: _fx_parts(raw, c) for c in codes}
    market = theory.cross_section({c: (p["periods"], p["log_rv"]) for c, p in parts.items()})
    out = []
    for code in codes:
        own = parts[code]
        periods, rv = own["periods"], own["log_rv"]
        carry, carry_known = theory.with_flag(_carry(raw, COUNTRY[code], periods))
        columns = [
            rv,
            own["log_rv_week"],
            own["log_rv_day"],
            theory.rolling_mean(rv, 3),
            np.abs(own["dlog"]),
            theory.same_period(market, periods),
            carry,
            carry_known,
        ]
        out.append(Series(code, periods, np.column_stack(columns), rv))
    return out


def build_t05(data_dir: Path = DATA) -> tuple[Panel, Raw]:
    raw = raw_fx(data_dir)
    codes = _floating(raw)
    omitted = {k: v for k, v in _fx_omitted(raw, codes).items() if k.startswith("carry")}
    panel = assemble(
        panel_id="T05",
        name="t05_fx_volatility",
        title="Exchange-rate volatility, next month's log realised volatility (H.10, daily)",
        frequency="M",
        series=series_t05(raw),
        channels=T05_CHANNELS,
        target_channel=0,
        sources=(FX_FILE, RATES_FILE, CPI_FILE),
        excluded=dict(PEGGED),
        omitted_inputs=omitted,
        timing=FX_TIMING_NOTES[:1]
        + (f"a month's realised volatility needs {MIN_RETURNS} daily returns",),
    )
    return panel, raw


# ---------------------------------------------------------------- T06


T06_TIMING = {"price": Timing("M")}
T06_CHANNELS = (
    Channel("dlog", "R", "100 x log change of the monthly average price (the target's past)"),
    Channel("month_sin", "R", "sine of the calendar month (prices are not adjusted)", False),
    Channel("month_cos", "R", "cosine of the calendar month", False),
    Channel("dlog_3", "E", "100 x log change over 3 months (own momentum, a carry proxy)"),
    Channel("dlog_12", "E", "100 x log change over 12 months (own momentum)"),
    Channel("gap_12", "E", "100 x log price over its 12-month mean (mean reversion)"),
    Channel("group_dlog", "E", "mean log change of the commodity's Pink Sheet group this month"),
    Channel("all_dlog", "E", "mean log change of all the panel's commodities this month"),
)


def raw_t06(data_dir: Path = DATA) -> Raw:
    pink = pink_prices(data_dir)
    return {"price": {f"{g}|{c}": (p, v) for c, (g, p, v) in pink.items()}}


def series_t06(raw: Raw) -> list[Series]:
    parts = {}
    for key, (p, v) in raw["price"].items():
        periods, price = on_grid(p, v, 1)
        if len(periods) < 2:
            continue
        logs = np.log(price)
        parts[key] = (periods, logs, 100.0 * theory.change(logs, 1), price)
    moves = {k: (v[0], v[2]) for k, v in parts.items()}
    everything = theory.cross_section(moves)
    by_group = {
        group: theory.cross_section({k: m for k, m in moves.items() if k.split("|")[0] == group})
        for group in {k.split("|")[0] for k in moves}
    }
    out = []
    for key, (periods, logs, dlog, price) in sorted(
        parts.items(), key=lambda i: i[0].split("|")[1]
    ):
        group = key.split("|")[0]
        sin, cos = theory.calendar(periods, "M")
        columns = [
            dlog,
            sin,
            cos,
            100.0 * theory.change(logs, 3),
            100.0 * theory.change(logs, 12),
            100.0 * (logs - np.log(theory.rolling_mean(price, 12))),
            theory.same_period(by_group[group], periods),
            theory.same_period(everything, periods),
        ]
        out.append(Series(key.split("|")[1], periods, np.column_stack(columns), dlog))
    return out


def build_t06(data_dir: Path = DATA) -> tuple[Panel, Raw]:
    raw = raw_t06(data_dir)
    panel = assemble(
        panel_id="T06",
        name="t06_commodities",
        title="Commodities, next month's log change of the average price (World Bank Pink Sheet)",
        frequency="M",
        series=series_t06(raw),
        channels=T06_CHANNELS,
        target_channel=0,
        sources=(PINK_FILE,),
        seasonal=True,
        zero=True,
        omitted_inputs={
            "the dollar's move from T04": "the H.10 rates cover 2000-2019 only, so the input "
            "would be missing from the whole training part; there is no longer dollar index in "
            "the sources",
        },
        timing=(
            "every Pink Sheet price of a month comes out in the same release (early in the next "
            "month); the forecast for month t+1 is made when month t is published",
            "commodities kept: a positive price in every month of the file (a survivorship "
            "choice fixed by the protocol's 'full monthly history')",
        ),
    )
    return panel, raw


BUILDERS = {"T04": build_t04, "T05": build_t05, "T06": build_t06}
SERIES = {"T04": series_t04, "T05": series_t05, "T06": series_t06}
TIMINGS = {"T04": FX_TIMING, "T05": FX_TIMING, "T06": T06_TIMING}
