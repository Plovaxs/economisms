"""Track T panels T09 (systemic banking crises) and T10 (public debt), annual, 18 countries.

Both read the Jordà-Schularick-Taylor Macrohistory Database (release 6, 1870-2020). T09
forecasts whether a systemic banking crisis starts within the next two years, with two label
sets: JST's own crisis starts (T09) and the Laeven-Valencia (2026) episodes (T09_lv, from 1970,
the start of their coverage). T10 forecasts next year's change in public debt to GDP.

Timing: a year's values are treated as known when the next year is forecast. National accounts
for a year are published in the first months of the next, so a forecast is in fact made early in
the year it forecasts; JST is also a revised (not real-time) vintage. Both points are stated in
the manifests. The split is by year, so every country's same years fall in the same part.
"""

from __future__ import annotations

import csv
import io
import struct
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
)

JST_FILE = "jst_macrohistory_r6.dta"
LV_FILE = "laeven_valencia_2026_table_a1.csv"
LV_FIRST_YEAR = 1970
"""Laeven-Valencia list every systemic banking crisis from 1970: a country-year without one is a
zero from then on, and unknown before."""
LV_NAMES = {
    "BEL": "Belgium",
    "CHE": "Switzerland",
    "DEU": "Germany",
    "DNK": "Denmark",
    "ESP": "Spain",
    "FIN": "Finland",
    "FRA": "France",
    "GBR": "United Kingdom",
    "IRL": "Ireland",
    "ITA": "Italy",
    "JPN": "Japan",
    "NLD": "Netherlands",
    "NOR": "Norway",
    "PRT": "Portugal",
    "SWE": "Sweden",
    "USA": "United States",
}
"""JST countries in Table A1; Australia and Canada have no episode there (zero from 1970)."""
JST_VARIABLES = (
    "crisisJST",
    "rgdpmad",
    "cpi",
    "gdp",
    "tloans",
    "hpnom",
    "ca",
    "debtgdp",
    "ltrate",
    "revenue",
    "expenditure",
)
CREDIT_GAP_SMOOTHING = 1600.0
"""The Basel credit-to-GDP gap uses 400,000 on quarterly data; 400,000 / 4**4 (Ravn-Uhlig) is
about 1,600 on annual data."""
YEARS_SINCE_CAP = 20.0
ANNUAL = Timing("A")
TIMING = {"jst": ANNUAL, "lv": ANNUAL}

# ---------------------------------------------------------------- Stata reader

_MISSING_ABOVE = {
    "d": 8.988465674311579e307,
    "f": 1.7014117331926443e38,
    "l": 2147483620,
    "h": 32740,
    "b": 100,
}
_NUMERIC = {65526: "d", 65527: "f", 65528: "l", 65529: "h", 65530: "b"}
_SIZE = {"d": 8, "f": 4, "l": 4, "h": 2, "b": 1}


def read_stata(payload: bytes) -> dict[str, list[float | str | None]]:
    """A Stata 118 (.dta, Stata 14-18) file -> column name -> values (None where missing).

    Numeric and fixed-width string columns only; long strings (strL) are refused. Written for
    one known file, so anything unusual raises rather than guesses."""
    if not payload.startswith(b"<stata_dta><header><release>118</release>"):
        raise DataError("not a Stata 118 file")
    order = {b"LSF": "<", b"MSF": ">"}.get(payload[52:55])
    if order is None or payload[55:70] != b"</byteorder><K>" or payload[72:79] != b"</K><N>":
        raise DataError("unreadable Stata header")
    k = struct.unpack_from(order + "H", payload, 70)[0]
    n = struct.unpack_from(order + "Q", payload, 79)[0]
    start = payload.index(b"<map>") + 5
    offsets = struct.unpack_from(order + "14Q", payload, start)
    types = struct.unpack_from(f"{order}{k}H", payload, offsets[2] + len(b"<variable_types>"))
    names_at = offsets[3] + len(b"<varnames>")
    names = [
        payload[names_at + 129 * i : names_at + 129 * (i + 1)].split(b"\0")[0].decode("utf-8")
        for i in range(k)
    ]
    widths, codes = [], []
    for code in types:
        if code in _NUMERIC:
            codes.append(_NUMERIC[code])
            widths.append(_SIZE[_NUMERIC[code]])
        elif 1 <= code <= 2045:
            codes.append("s")
            widths.append(code)
        else:
            raise DataError(f"Stata type {code} (strL or unknown) is not read")
    row = sum(widths)
    data = offsets[9] + len(b"<data>")
    if payload[offsets[9] : data] != b"<data>" or data + row * n > len(payload):
        raise DataError("the Stata data section does not match its map")
    columns: dict[str, list[float | str | None]] = {name: [] for name in names}
    for r in range(n):
        at = data + r * row
        for name, code, width in zip(names, codes, widths, strict=True):
            if code == "s":
                text = payload[at : at + width].split(b"\0")[0].decode("utf-8")
                columns[name].append(text)
            else:
                value = struct.unpack_from(order + code, payload, at)[0]
                columns[name].append(None if value > _MISSING_ABOVE[code] else float(value))
            at += width
    return columns


# ---------------------------------------------------------------- raw data


def read_jst(payload: bytes) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """JST -> "ISO/variable" -> (years as datetime64[M] January, values), years consecutive."""
    table = read_stata(payload)
    missing = {"iso", "year", *JST_VARIABLES} - set(table)
    if missing:
        raise DataError(f"JST lacks {sorted(missing)}")
    iso = [str(x) for x in table["iso"]]
    years = np.array([float(x) if x is not None else np.nan for x in table["year"]])
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for country in sorted(set(iso)):
        rows = np.array([i for i, c in enumerate(iso) if c == country])
        own = years[rows]
        order = np.argsort(own)
        rows, own = rows[order], own[order]
        if np.any(np.diff(own) != 1):
            raise DataError(f"JST {country}: years are not consecutive")
        periods = np.array([f"{int(y)}-01" for y in own], dtype="datetime64[M]")
        for variable in JST_VARIABLES:
            column = table[variable]
            values = np.array([np.nan if column[i] is None else column[i] for i in rows], float)
            out[f"{country}/{variable}"] = (periods, values)
    return out


def read_lv(payload: bytes, last_year: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Table A1 -> ISO -> (years LV_FIRST_YEAR..last_year, 1 in a crisis start year, else 0),
    for the JST countries."""
    rows = list(csv.DictReader(io.StringIO(payload.decode("utf-8"))))
    starts: dict[str, set[int]] = {}
    for row in rows:
        starts.setdefault(row["country"], set()).add(int(row["start"]))
    unknown = set(LV_NAMES.values()) - set(starts)
    if unknown:
        raise DataError(f"Laeven-Valencia list lacks {sorted(unknown)}")
    years = np.arange(LV_FIRST_YEAR, last_year + 1)
    periods = np.array([f"{y}-01" for y in years], dtype="datetime64[M]")
    out = {}
    for country in ("AUS", "CAN", *LV_NAMES):
        own = starts.get(LV_NAMES.get(country, ""), set())
        out[country] = (periods, np.array([float(y in own) for y in years]))
    return out


def raw_jst(data_dir: Path = DATA, with_lv: bool = False) -> Raw:
    jst = read_jst(checked_bytes(JST_FILE, data_dir))
    raw: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {"jst": dict(jst)}
    if with_lv:
        last = max(int(str(p[-1])[:4]) for p, _ in jst.values())
        raw["lv"] = read_lv(checked_bytes(LV_FILE, data_dir), last + 1)
    return raw


def countries(raw: Raw) -> list[str]:
    return sorted({key.split("/")[0] for key in raw["jst"]})


def _column(raw: Raw, country: str, variable: str, periods: np.ndarray) -> np.ndarray:
    return theory.same_period(raw["jst"][f"{country}/{variable}"], periods)


def _growth(x: np.ndarray) -> np.ndarray:
    """100 times the change of the log; NaN where either year is missing or not positive."""
    with np.errstate(invalid="ignore", divide="ignore"):
        logs = np.where(x > 0, np.log(np.where(x > 0, x, 1.0)), np.nan)
    out: np.ndarray = 100.0 * theory.change(logs, 1)
    return out


def _years_since(starts: np.ndarray) -> np.ndarray:
    """Years since the last crisis start up to and including t, capped (cap before any)."""
    out = np.full(len(starts), YEARS_SINCE_CAP)
    last = None
    for t, s in enumerate(starts):
        if s == 1.0:
            last = t
        if last is not None:
            out[t] = min(float(t - last), YEARS_SINCE_CAP)
    return out


def _flagged(values: np.ndarray, known: np.ndarray) -> np.ndarray:
    result: np.ndarray = np.where(known.astype(bool), values, 0.0)
    return result


def _known(*parts: np.ndarray) -> np.ndarray:
    result: np.ndarray = np.isfinite(np.column_stack(parts)).all(axis=1).astype(float)
    return result


def _real_credit_growth(raw: Raw, country: str, periods: np.ndarray) -> np.ndarray:
    loans = _column(raw, country, "tloans", periods)
    prices = _column(raw, country, "cpi", periods)
    with np.errstate(invalid="ignore", divide="ignore"):
        return _growth(loans / prices)


def _periods(raw: Raw, country: str) -> np.ndarray:
    periods: np.ndarray = raw["jst"][f"{country}/crisisJST"][0]
    return periods


# ---------------------------------------------------------------- T09

T09_CHANNELS = (
    Channel("crisis_start", "R", "1 if a systemic banking crisis started this year (JST)", False),
    Channel("crisis_known", "R", "1 where JST rates this year", False),
    Channel(
        "years_since_crisis",
        "R",
        f"years since the last JST crisis start (cap {YEARS_SINCE_CAP:g})",
    ),
    Channel("real_gdp_growth", "R", "100 x change of log real GDP per head (Maddison)"),
    Channel("inflation", "R", "100 x change of log CPI"),
    Channel("macro_known", "R", "1 where both exist", False),
    Channel("credit_growth", "E", "100 x change of log real bank loans (loans / CPI)"),
    Channel("credit_gdp_change_5", "E", "5-year change of loans to GDP, percentage points"),
    Channel(
        "credit_gap",
        "E",
        f"loans to GDP minus its one-sided HP trend (smoothing {CREDIT_GAP_SMOOTHING:g}, the "
        "annual equivalent of the Basel gap)",
    ),
    Channel("credit_known", "E", "1 where the three credit inputs exist", False),
    Channel("global_credit", "E", "mean real credit growth across the JST countries this year"),
    Channel("global_known", "E", "1 where any country has it", False),
    Channel("house_price_growth", "E", "100 x change of log real house prices"),
    Channel("house_known", "E", "1 where it exists", False),
    Channel("current_account", "E", "current account, % of GDP"),
    Channel("public_debt", "E", "public debt, % of GDP"),
    Channel("real_rate", "E", "long-term rate minus inflation"),
    Channel("external_known", "E", "1 where current account, debt and the rate exist", False),
)


def _global_credit(raw: Raw) -> tuple[np.ndarray, np.ndarray]:
    parts = {}
    for country in countries(raw):
        periods = _periods(raw, country)
        parts[country] = (periods, _real_credit_growth(raw, country, periods))
    return theory.cross_section(parts)


def _t09_channels(raw: Raw, country: str, world: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    periods = _periods(raw, country)
    crisis = _column(raw, country, "crisisJST", periods)
    starts = np.where(np.isfinite(crisis), crisis, 0.0)
    growth = _growth(_column(raw, country, "rgdpmad", periods))
    inflation = _growth(_column(raw, country, "cpi", periods))
    macro_known = _known(growth, inflation)
    gdp = _column(raw, country, "gdp", periods)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = 100.0 * _column(raw, country, "tloans", periods) / gdp
    credit = _real_credit_growth(raw, country, periods)
    credit_5 = theory.change(ratio, 5)
    gap = theory.hp_gap(ratio, CREDIT_GAP_SMOOTHING)
    credit_known = _known(credit, credit_5, gap)
    global_value, global_known = theory.with_flag(theory.same_period(world, periods))
    prices = _column(raw, country, "cpi", periods)
    with np.errstate(invalid="ignore", divide="ignore"):
        house = _growth(_column(raw, country, "hpnom", periods) / prices)
    house_value, house_known = theory.with_flag(house)
    with np.errstate(invalid="ignore", divide="ignore"):
        account = 100.0 * _column(raw, country, "ca", periods) / gdp
    debt = 100.0 * _column(raw, country, "debtgdp", periods)
    real_rate = _column(raw, country, "ltrate", periods) - inflation
    external_known = _known(account, debt, real_rate)
    columns = [
        starts,
        np.isfinite(crisis).astype(float),
        _years_since(starts),
        _flagged(growth, macro_known),
        _flagged(inflation, macro_known),
        macro_known,
        _flagged(credit, credit_known),
        _flagged(credit_5, credit_known),
        _flagged(gap, credit_known),
        credit_known,
        global_value,
        global_known,
        house_value,
        house_known,
        _flagged(account, external_known),
        _flagged(debt, external_known),
        _flagged(real_rate, external_known),
        external_known,
    ]
    result: np.ndarray = np.column_stack(columns)
    return result


def within_two_years(starts: np.ndarray, following: np.ndarray) -> np.ndarray:
    """y[s] = 1 if a crisis starts in year s or in the year after (`following[s]`), NaN where that
    is not settled. The panel's target at decision year t is y[t + 1]: a start in t + 1 or t + 2."""
    out = np.fmax(starts, following)
    settled = (starts == 1.0) | (following == 1.0) | (np.isfinite(starts) & np.isfinite(following))
    result: np.ndarray = np.where(settled, out, np.nan)
    return result


def _t09_series(raw: Raw, label: str) -> list[Series]:
    if not raw.get("jst"):
        return []
    world = _global_credit(raw)
    out = []
    for country in countries(raw):
        periods = _periods(raw, country)
        if len(periods) < 2:
            continue
        nan = np.full(len(periods), np.nan)
        if label == "jst":
            source = raw["jst"][f"{country}/crisisJST"]
        else:
            source = raw.get("lv", {}).get(country, (periods[:0], nan[:0]))
        starts = theory.same_period(source, periods) if len(source[0]) else nan
        following = (
            theory.same_period(source, periods + np.timedelta64(12, "M")) if len(source[0]) else nan
        )
        channels = _t09_channels(raw, country, world)
        out.append(Series(country, periods, channels, within_two_years(starts, following)))
    return out


def series_t09(raw: Raw) -> list[Series]:
    return _t09_series(raw, "jst")


def series_t09_lv(raw: Raw) -> list[Series]:
    return _t09_series(raw, "lv")


_T09_TIMING = (
    "a year's values are treated as known when the next year is forecast (national accounts "
    "are published early in the next year; JST is a revised vintage, not real time)",
    "the target at decision year t is a crisis start in t + 1 or t + 2; the basic rules read "
    "the label one year late (a start in t + 1 is known only at the end of t + 1)",
    "the split is by year: every country's same years fall in the same part",
    "the global credit input is the mean of the same year's values across countries",
)
_T09_OMITTED = {
    "post-crisis years": "kept, not dropped (Bussière-Fratzscher post-crisis bias): "
    "years_since_crisis tells the models where they are",
}


def build_t09(data_dir: Path = DATA) -> tuple[Panel, Raw]:
    raw = raw_jst(data_dir)
    panel = assemble(
        panel_id="T09",
        name="t09_crisis",
        title="Systemic banking crisis starting within two years (JST R6 crisis dates)",
        frequency="A",
        series=series_t09(raw),
        channels=T09_CHANNELS,
        target_channel=None,
        kind="classification",
        label_lag=1,
        zero=True,
        sources=(JST_FILE,),
        omitted_inputs=_T09_OMITTED,
        timing=_T09_TIMING,
    )
    return panel, raw


def build_t09_lv(data_dir: Path = DATA) -> tuple[Panel, Raw]:
    raw = raw_jst(data_dir, with_lv=True)
    panel = assemble(
        panel_id="T09_lv",
        name="t09_crisis_lv",
        title="Systemic banking crisis starting within two years (Laeven-Valencia 2026 dates, "
        f"from {LV_FIRST_YEAR})",
        frequency="A",
        series=series_t09_lv(raw),
        channels=T09_CHANNELS,
        target_channel=None,
        kind="classification",
        label_lag=1,
        zero=True,
        sources=(JST_FILE, LV_FILE),
        omitted_inputs=_T09_OMITTED,
        timing=(
            *_T09_TIMING,
            f"labels exist from {LV_FIRST_YEAR}; the inputs (crisis history included) are JST's",
        ),
    )
    return panel, raw


# ---------------------------------------------------------------- T10

T10_CHANNELS = (
    Channel("debt_change", "R", "change of public debt to GDP this year, percentage points"),
    Channel("debt", "R", "public debt, % of GDP"),
    Channel("debt_known", "R", "1 where this and last year's debt exist", False),
    Channel("nominal_growth", "R", "nominal GDP growth, %"),
    Channel("real_gdp_growth", "R", "100 x change of log real GDP per head (Maddison)"),
    Channel("growth_known", "R", "1 where both exist", False),
    Channel(
        "interest_growth_term",
        "E",
        "debt-dynamics term (r - g) / (1 + g) x last year's debt, with r the long-term rate and "
        "g nominal GDP growth, percentage points",
    ),
    Channel("dynamics_known", "E", "1 where it exists", False),
    Channel(
        "balance",
        "E",
        "government revenue minus expenditure, % of GDP (the overall balance: JST has no "
        "interest payments, so no primary balance)",
    ),
    Channel("balance_known", "E", "1 where it exists", False),
    Channel("inflation", "E", "100 x change of log CPI"),
    Channel("inflation_known", "E", "1 where it exists", False),
    Channel(
        "crisis_recent",
        "E",
        "1 if a JST banking crisis started this year or in the two before",
        False,
    ),
)


def series_t10(raw: Raw) -> list[Series]:
    if not raw.get("jst"):
        return []
    out = []
    for country in countries(raw):
        periods = _periods(raw, country)
        if len(periods) < 2:
            continue
        debt = 100.0 * _column(raw, country, "debtgdp", periods)
        change = theory.change(debt, 1)
        debt_known = _known(change)
        gdp = _column(raw, country, "gdp", periods)
        with np.errstate(invalid="ignore", divide="ignore"):
            g = gdp / theory.lag(gdp, 1) - 1.0
            balance = (
                100.0
                * (
                    _column(raw, country, "revenue", periods)
                    - _column(raw, country, "expenditure", periods)
                )
                / gdp
            )
        real = _growth(_column(raw, country, "rgdpmad", periods))
        growth_known = _known(g, real)
        rate = _column(raw, country, "ltrate", periods) / 100.0
        with np.errstate(invalid="ignore", divide="ignore"):
            dynamics = (rate - g) / (1.0 + g) * theory.lag(debt, 1)
        dynamics_value, dynamics_known = theory.with_flag(dynamics)
        balance_value, balance_known = theory.with_flag(balance)
        inflation_value, inflation_known = theory.with_flag(
            _growth(_column(raw, country, "cpi", periods))
        )
        crisis = _column(raw, country, "crisisJST", periods)
        starts = np.where(np.isfinite(crisis), crisis, 0.0)
        recent = np.fmax(starts, np.fmax(theory.lag(starts, 1), theory.lag(starts, 2)))
        columns = [
            _flagged(change, debt_known),
            _flagged(debt, debt_known),
            debt_known,
            _flagged(100.0 * g, growth_known),
            _flagged(real, growth_known),
            growth_known,
            dynamics_value,
            dynamics_known,
            balance_value,
            balance_known,
            inflation_value,
            inflation_known,
            np.where(np.isfinite(recent), recent, 0.0),
        ]
        out.append(Series(country, periods, np.column_stack(columns), change))
    return out


def build_t10(data_dir: Path = DATA) -> tuple[Panel, Raw]:
    raw = raw_jst(data_dir)
    panel = assemble(
        panel_id="T10",
        name="t10_public_debt",
        title="Next year's change in public debt to GDP (JST R6)",
        frequency="A",
        series=series_t10(raw),
        channels=T10_CHANNELS,
        target_channel=0,
        zero=True,
        sources=(JST_FILE,),
        omitted_inputs={
            "primary balance": "JST has revenue and expenditure but no interest payments; the "
            "overall balance is used",
        },
        timing=(
            "a year's values are treated as known when the next year is forecast (national "
            "accounts are published early in the next year; JST is a revised vintage)",
            "the split is by year: every country's same years fall in the same part",
            "war years are kept: debt to GDP moves most then, and the protocol drops no period",
        ),
    )
    return panel, raw


BUILDERS = {"T09": build_t09, "T09_lv": build_t09_lv, "T10": build_t10}
SERIES = {"T09": series_t09, "T09_lv": series_t09_lv, "T10": series_t10}
TIMINGS = {"T09": TIMING, "T09_lv": TIMING, "T10": TIMING}
