"""Track T panels T01 (PPI), T02 (unemployment), T03 (GDP growth) and T12 (liquidity).

Each panel has a reader (raw files -> `Raw`), a pure builder (`Raw` -> `Series`, checked for
look-ahead) and `build_*` that assembles the `Panel`. Inputs from other sources follow the
publication timing in each panel's `TIMING`.
"""

from __future__ import annotations

import csv
import io
import json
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
    is_country,
    on_grid,
    ordered,
    period,
)

PPI_FILE = "bls_ppi_groups.json"
UNEMPLOYMENT_FILE = "oecd_unemployment_monthly.csv"
GDP_FILE = "oecd_qna_real_growth.csv"
LIQUIDITY_FILE = "pastor_stambaugh_liquidity.txt"
PPI_ALL = "WPU00000000"
PPI_UPSTREAM = {"farm": "WPU01", "fuels": "WPU05", "metals": "WPU10"}
UNEMPLOYMENT_YEARS = 20
GDP_YEARS = 25
GDP_LAG_MONTHS = 3
"""A quarter's GDP is used from three months after the quarter ends (conservative: most OECD
first estimates come within two)."""


def same_period(source: tuple[np.ndarray, np.ndarray], periods: np.ndarray) -> np.ndarray:
    """The source's value of the same period (same release), NaN where it has none."""
    lookup = dict(zip(source[0].tolist(), source[1].tolist(), strict=True))
    return np.array([lookup.get(q, np.nan) for q in periods.tolist()], dtype=float)


def _left_out(entities: Mapping[str, object], kept: set[str], short: str) -> dict[str, str]:
    return {
        a: (short if is_country(a) else "an aggregate, not a country")
        for a in entities
        if a not in kept
    }


# ---------------------------------------------------------------- readers


def read_bls(payload: bytes) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """BLS API v2 responses (a list of them) -> series id -> monthly (periods, values)."""
    pairs: dict[str, dict[np.datetime64, float]] = {}
    for response in json.loads(payload):
        if response.get("status") != "REQUEST_SUCCEEDED":
            raise DataError("a BLS response did not succeed")
        for entry in response["Results"]["series"]:
            own = pairs.setdefault(entry["seriesID"], {})
            for obs in entry["data"]:
                if not obs["period"].startswith("M") or obs["period"] == "M13":
                    continue
                key = np.datetime64(f"{obs['year']}-{obs['period'][1:]}", "M")
                if key in own:
                    raise DataError(f"{entry['seriesID']}: {key} appears twice")
                try:
                    own[key] = float(obs["value"])
                except ValueError:
                    own[key] = float("nan")
    return {k: ordered(v) for k, v in pairs.items() if v}


def read_oecd(
    payload: bytes, keep: Mapping[str, str], entity: str = "REF_AREA"
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """An OECD SDMX CSV (one row per observation) -> entity -> (periods, values)."""
    pairs: dict[str, list[tuple[np.datetime64, float]]] = {}
    for row in csv.DictReader(io.StringIO(payload.decode("utf-8-sig"))):
        if any(row[k] != v for k, v in keep.items()):
            continue
        value = row["OBS_VALUE"]
        pairs.setdefault(row[entity], []).append(
            (period(row["TIME_PERIOD"]), float(value) if value else float("nan"))
        )
    out = {}
    for name, items in pairs.items():
        try:
            out[name] = ordered(items)
        except DataError as error:
            raise DataError(f"{name}: {error}") from error
    return out


def read_pastor_stambaugh(payload: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Column 2 (aggregate liquidity level); -99 marks a missing month. Column 3 (innovations) is
    not read: it comes from a regression over the whole sample."""
    pairs = []
    for line in payload.decode("utf-8").splitlines():
        parts = line.split()
        if not parts or not parts[0].isdigit():
            continue
        value = float(parts[1])
        pairs.append((period(parts[0]), float("nan") if value <= -99.0 else value))
    return ordered(pairs)


# ---------------------------------------------------------------- T01 PPI

T01_TIMING = {"ppi": Timing("M"), "commodity": Timing("M", 1)}
"""Commodity prices from T06 enter lagged one month (protocol section 8.1)."""
T01_CHANNELS = (
    Channel("dlog", "R", "100 x log change of the index this month (the target's own past)"),
    Channel("month_sin", "R", "sine of the calendar month (the indices are not adjusted)", False),
    Channel("month_cos", "R", "cosine of the calendar month", False),
    Channel("dlog_3", "E", "100 x log change over 3 months (momentum)"),
    Channel("dlog_12", "E", "100 x log change over 12 months (momentum)"),
    Channel("gap_12", "E", "100 x log of the index over its 12-month mean (mean reversion)"),
    Channel("all_dlog", "E", "all-commodities index, 100 x log change this month"),
    Channel("all_gap_12", "E", "all-commodities index, gap to its 12-month mean"),
    Channel("all_known", "E", "1 where the all-commodities index exists", False),
    *(
        item
        for group, sid in PPI_UPSTREAM.items()
        for item in (
            Channel(f"{group}_dlog", "E", f"upstream group {sid} ({group}), log change"),
            Channel(f"{group}_known", "E", f"1 where {sid} exists", False),
        )
    ),
    *(
        Channel(
            f"commodity_{group}",
            "E",
            f"mean log price change of the Pink Sheet {group} commodities (T06), last month",
        )
        for group in ("food", "energy", "metals")
    ),
    Channel("commodity_known", "E", "1 where last month's commodity prices exist", False),
)


def raw_t01(data_dir: Path = DATA) -> Raw:
    from prometheus.selection.panels import markets

    return {
        "ppi": read_bls(checked_bytes(PPI_FILE, data_dir)),
        "commodity": markets.commodity_group_moves(markets.pink_prices(data_dir)),
    }


def _ppi_parts(periods: np.ndarray, levels: np.ndarray) -> dict[str, np.ndarray]:
    logs = np.log(levels)
    return {
        "dlog": 100.0 * theory.change(logs, 1),
        "gap_12": 100.0 * (logs - np.log(theory.rolling_mean(levels, 12))),
    }


def series_t01(raw: Raw) -> list[Series]:
    ppi = raw["ppi"]
    runs = {sid: on_grid(p, v, 1) for sid, (p, v) in ppi.items()}
    parts = {sid: (p, _ppi_parts(p, v)) for sid, (p, v) in runs.items() if len(p) > 1}
    out = []
    for sid, (periods, levels) in sorted(runs.items()):
        if len(periods) < 2:
            continue
        logs = np.log(levels)
        own = parts[sid][1]
        sin, cos = theory.calendar(periods, "M")
        columns = [
            own["dlog"],
            sin,
            cos,
            100.0 * theory.change(logs, 3),
            100.0 * theory.change(logs, 12),
            own["gap_12"],
        ]
        groups = ((PPI_ALL, ("dlog", "gap_12")), *((u, ("dlog",)) for u in PPI_UPSTREAM.values()))
        for other, names in groups:
            if other in parts:
                got = [same_period((parts[other][0], parts[other][1][n]), periods) for n in names]
            else:
                got = [np.full(len(periods), np.nan) for _ in names]
            known = np.all([np.isfinite(g) for g in got], axis=0)
            columns.extend(np.where(known, g, 0.0) for g in got)
            columns.append(known.astype(float))
        commodity = []
        for group in ("food", "energy", "metals"):
            source = raw["commodity"].get(group)
            if source is None:
                commodity.append(np.full(len(periods), np.nan))
                continue
            value, flag = theory.available_at(*source, T01_TIMING["commodity"], periods)
            commodity.append(np.where(flag > 0, value, np.nan))
        known = np.all([np.isfinite(c) for c in commodity], axis=0)
        columns.extend(np.where(known, c, 0.0) for c in commodity)
        columns.append(known.astype(float))
        out.append(Series(sid, periods, np.column_stack(columns), own["dlog"]))
    return out


def build_t01(data_dir: Path = DATA) -> tuple[Panel, Raw]:
    raw = raw_t01(data_dir)
    empty = sorted(
        s for s in ("WPU00000000", *(f"WPU{n:02d}" for n in range(1, 16))) if s not in raw["ppi"]
    )
    panel = assemble(
        panel_id="T01",
        name="t01_ppi",
        title="PPI, next month's log change, all commodities and major groups (BLS)",
        frequency="M",
        series=series_t01(raw),
        channels=T01_CHANNELS,
        target_channel=0,
        sources=(PPI_FILE, "kaggle_pink_sheet_monthly.zip"),
        seasonal=True,
        zero=True,
        excluded={s: "the BLS API returned no observations for this series" for s in empty},
        timing=(
            "all PPI series of a month come out in the same release; the forecast for month "
            "t+1 is made when month t is published",
            "commodity prices (T06's commodities) enter lagged one month: at month t the "
            "inputs are month t-1's mean log price changes",
        ),
    )
    return panel, raw


# ---------------------------------------------------------------- T02 unemployment

T02_TIMING = {"une": Timing("M"), "gdp": Timing("Q", GDP_LAG_MONTHS)}
T02_CHANNELS = (
    Channel("change", "R", "change in the unemployment rate this month (the target's own past)"),
    Channel("rate", "R", "the unemployment rate, seasonally adjusted, percent of labour force"),
    Channel("hp_gap", "E", "rate minus its one-sided HP trend (smoothing 129600)"),
    Channel("sahm", "E", "Sahm rule: 3-month mean minus its minimum over the previous 12 months"),
    Channel("month_sin", "E", "sine of the calendar month (seasonal term)", False),
    Channel("month_cos", "E", "cosine of the calendar month (seasonal term)", False),
    Channel("okun_growth", "E", "latest published real GDP growth, quarter on quarter (Okun)"),
    Channel("okun_known", "E", "1 where the country has published GDP growth", False),
)


def raw_t02(data_dir: Path = DATA) -> Raw:
    return {
        "une": read_oecd(checked_bytes(UNEMPLOYMENT_FILE, data_dir), {"ADJUSTMENT": "Y"}),
        "gdp": _gdp(data_dir),
    }


def _gdp(data_dir: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    return read_oecd(
        checked_bytes(GDP_FILE, data_dir),
        {"FREQ": "Q", "TRANSACTION": "B1GQ", "SECTOR": "S1", "TRANSFORMATION": "G1"},
    )


def series_t02(raw: Raw, years: int = UNEMPLOYMENT_YEARS) -> list[Series]:
    out = []
    for area, (p, v) in sorted(raw["une"].items()):
        periods, rate = on_grid(p, v, 1)
        if not is_country(area) or np.isfinite(rate).sum() < 12 * years:
            continue
        change = theory.change(rate, 1)
        sin, cos = theory.calendar(periods, "M")
        gdp_periods, growth = raw["gdp"].get(area, (np.array([], "datetime64[M]"), np.array([])))
        okun, known = theory.available_at(gdp_periods, growth, T02_TIMING["gdp"], periods)
        columns = [
            change,
            rate,
            theory.hp_gap(rate, 129600.0),
            theory.sahm(rate),
            sin,
            cos,
            okun,
            known,
        ]
        out.append(Series(area, periods, np.column_stack(columns), change))
    return out


def build_t02(data_dir: Path = DATA) -> tuple[Panel, Raw]:
    raw = raw_t02(data_dir)
    series = series_t02(raw)
    kept = {s.name for s in series}
    panel = assemble(
        panel_id="T02",
        name="t02_unemployment",
        title="Unemployment, next month's change in the rate, OECD countries with 20 years",
        frequency="M",
        series=series,
        channels=T02_CHANNELS,
        target_channel=0,
        sources=(UNEMPLOYMENT_FILE, GDP_FILE),
        zero=True,
        excluded=_left_out(raw["une"], kept, f"fewer than {UNEMPLOYMENT_YEARS} years of months"),
        timing=(
            "the forecast for month t+1 is made when month t's rate is published",
            f"a quarter's GDP growth is used from {GDP_LAG_MONTHS} months after the quarter ends",
        ),
    )
    return panel, raw


# ---------------------------------------------------------------- T03 GDP

T03_TIMING = {"gdp": Timing("Q"), "une": Timing("M")}
T03_CHANNELS = (
    Channel("growth", "R", "real GDP growth this quarter, quarter on quarter, percent"),
    Channel("mean_4", "E", "mean growth over the last four quarters"),
    Channel(
        "output_gap",
        "E",
        "100 x log real GDP (from growth) minus its one-sided HP trend (smoothing 1600)",
    ),
    Channel("unemployment_change", "E", "change in the quarter's mean unemployment rate (T02)"),
    Channel("unemployment_known", "E", "1 where the country's unemployment rate exists", False),
)


def raw_t03(data_dir: Path = DATA) -> Raw:
    return {
        "gdp": _gdp(data_dir),
        "une": read_oecd(checked_bytes(UNEMPLOYMENT_FILE, data_dir), {"ADJUSTMENT": "Y"}),
    }


def quarterly_mean(periods: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean of each quarter that has all three months (periods are the quarter's first month)."""
    months = periods.astype("datetime64[M]").astype(int)
    quarter = months - months % 3
    totals: dict[int, list[float]] = {}
    for q, v in zip(quarter.tolist(), values.tolist(), strict=True):
        if np.isfinite(v):
            totals.setdefault(q, []).append(v)
    full = sorted(q for q, v in totals.items() if len(v) == 3)
    return (
        np.array(full, dtype="datetime64[M]"),
        np.array([np.mean(totals[q]) for q in full], dtype=float),
    )


def series_t03(raw: Raw, years: int = GDP_YEARS) -> list[Series]:
    out = []
    for area, (p, v) in sorted(raw["gdp"].items()):
        periods, growth = on_grid(p, v, 3)
        if not is_country(area) or np.isfinite(growth).sum() < 4 * years:
            continue
        level = 100.0 * np.cumsum(np.log1p(growth / 100.0))
        unemployment = np.full(len(periods), np.nan)
        known = np.zeros(len(periods))
        if area in raw["une"]:
            quarters, means = quarterly_mean(*raw["une"][area])
            change = theory.change(means, 1)
            change[1:][np.diff(quarters).astype(int) != 3] = np.nan
            lookup = dict(zip(quarters.tolist(), change.tolist(), strict=True))
            unemployment = np.array([lookup.get(q, np.nan) for q in periods.tolist()])
            known = np.isfinite(unemployment).astype(float)
        columns = [
            growth,
            theory.rolling_mean(growth, 4),
            theory.hp_gap(level, 1600.0),
            np.where(known > 0, unemployment, 0.0),
            known,
        ]
        out.append(Series(area, periods, np.column_stack(columns), growth))
    return out


def build_t03(data_dir: Path = DATA) -> tuple[Panel, Raw]:
    raw = raw_t03(data_dir)
    series = series_t03(raw)
    kept = {s.name for s in series}
    panel = assemble(
        panel_id="T03",
        name="t03_gdp",
        title="Real GDP growth, next quarter, OECD countries with 25 years",
        frequency="Q",
        series=series,
        channels=T03_CHANNELS,
        target_channel=0,
        sources=(GDP_FILE, UNEMPLOYMENT_FILE),
        excluded=_left_out(raw["gdp"], kept, f"fewer than {GDP_YEARS} years of quarters"),
        omitted_inputs={
            "term spread": "no long-term interest rates in the downloaded sources",
        },
        timing=(
            "the forecast for quarter q+1 is made when quarter q's GDP is published; the "
            "unemployment rates of quarter q's three months are out by then",
        ),
    )
    return panel, raw


# ---------------------------------------------------------------- T12 liquidity

T12_TIMING = {"liquidity": Timing("M"), "market": Timing("M")}
T12_CHANNELS = (
    Channel("liquidity", "R", "aggregate liquidity level this month (the target's own past)"),
    Channel("mean_3", "E", "mean liquidity over the last 3 months (HAR term)"),
    Channel("mean_12", "E", "mean liquidity over the last 12 months (HAR term)"),
    Channel("market_excess", "E", "US equal-weight industry excess return this month, percent"),
    Channel("market_log_rv", "E", "log realised volatility of that return this month"),
    Channel("market_known", "E", "1 where the market month exists", False),
)


def raw_t12(data_dir: Path = DATA, arena_dir: Path | None = None) -> Raw:
    from prometheus.arena.v2 import problems, sources

    liquidity = read_pastor_stambaugh(checked_bytes(LIQUIDITY_FILE, data_dir))
    rows = sources.read_checked(sources.DAILY_FILE, arena_dir or sources.DATA_DIR)
    header, body = rows[0], rows[1:]
    industries = [header.index(name) for name in sources.INDUSTRIES]
    rf = header.index("rf")
    days, simple, free = [], [], {}
    for row in body:
        if any(row[i] == "" for i in industries):
            continue
        day = np.datetime64(row[0], "D")
        days.append(day)
        simple.append(np.mean([float(row[i]) for i in industries]) / 100.0)
        if row[rf] != "":
            free[day.astype(object)] = float(row[rf]) / 100.0
    month = problems.monthly_from_daily(np.array(days), np.array(simple), free)
    periods = month["month"].astype("datetime64[M]")
    return {
        "liquidity": {"US": liquidity},
        "market": {"excess": (periods, month["excess"]), "log_rv": (periods, month["log_rv"])},
    }


def series_t12(raw: Raw) -> list[Series]:
    periods, level = on_grid(*raw["liquidity"]["US"], 1)
    if len(periods) < 2:
        return []
    columns = [level, theory.rolling_mean(level, 3), theory.rolling_mean(level, 12)]
    got = [same_period(raw["market"][name], periods) for name in ("excess", "log_rv")]
    known = np.all([np.isfinite(g) for g in got], axis=0)
    columns.extend(np.where(known, g, 0.0) for g in got)
    columns.append(known.astype(float))
    return [Series("US", periods, np.column_stack(columns), level)]


def build_t12(data_dir: Path = DATA, arena_dir: Path | None = None) -> tuple[Panel, Raw]:
    raw = raw_t12(data_dir, arena_dir)
    panel = assemble(
        panel_id="T12",
        name="t12_liquidity",
        title="Aggregate stock market liquidity (Pastor-Stambaugh), next month",
        frequency="M",
        series=series_t12(raw),
        channels=T12_CHANNELS,
        target_channel=0,
        sources=(LIQUIDITY_FILE, "arena_v2_data/french_daily_total_returns.csv"),
        omitted_inputs={
            "N2/N3 market series": "the arena's daily file has no US market column; the "
            "equal-weight mean of the 12 US industry portfolios stands in for it",
        },
        timing=(
            "the series is a research update published once a year; the forecast is made as if "
            "month t were known at its end (a stated limit)",
        ),
    )
    return panel, raw


BUILDERS = {"T01": build_t01, "T02": build_t02, "T03": build_t03, "T12": build_t12}
SERIES = {"T01": series_t01, "T02": series_t02, "T03": series_t03, "T12": series_t12}
TIMINGS = {"T01": T01_TIMING, "T02": T02_TIMING, "T03": T03_TIMING, "T12": T12_TIMING}
