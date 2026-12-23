"""Track T panels T14 (consumer behaviour, US retail sales) and T19 (capital flows).

T14 reads the Census monthly retail trade workbook (one sheet per year) with the standard library:
an xlsx file is a zip of XML parts. The panel uses the not seasonally adjusted estimates, because
the adjusted ones come from a two-sided seasonal filter re-estimated with later data, which would
put future information into every past month.

T19 reads IMF balance-of-payments flows (US dollars), GDP in domestic currency and the period-
average rate per dollar. Euro-area countries report GDP in euro for every quarter, but their rate
series stops when they adopt the euro; before adoption their legacy rate is divided by the
irrevocable conversion rate, after it the euro area's rate is used.
"""

from __future__ import annotations

import csv
import io
import re
import zipfile
from collections.abc import Mapping
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from prometheus.selection.panels import theory
from prometheus.selection.panels.core import (
    DATA,
    MAX_MEMBER_BYTES,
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
from prometheus.selection.panels.macro import UNEMPLOYMENT_FILE, read_oecd

MRTS_FILE = "census_mrts_1992_present.xlsx"
BOP_FILE = "imf_bop_direct_portfolio_quarterly.csv"
GDP_FILE = "imf_qnea_gdp_domestic_quarterly.csv"
ER_FILE = "imf_er_per_dollar_quarterly.csv"

MAJOR_KINDS: Mapping[int, str] = {
    441: "motor vehicle and parts dealers",
    442: "furniture and home furnishings stores",
    443: "electronics and appliance stores",
    444: "building material and garden dealers",
    445: "food and beverage stores",
    446: "health and personal care stores",
    447: "gasoline stations",
    448: "clothing and accessories stores",
    451: "sporting goods, hobby, music and book stores",
    452: "general merchandise stores",
    453: "miscellaneous store retailers",
    454: "nonstore retailers",
    722: "food services and drinking places",
}
"""The three-digit NAICS kinds of business the workbook lists under every year."""
TOTAL_LABEL = "Retail and food services sales, total"
MONTHS = {m: i + 1 for i, m in enumerate("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split())}
_SHEET_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_MONTH_LABEL = re.compile(r"^([A-Z][a-z]{2})[a-z]*\.?\s+(\d{4})")

FLOWS = {"D_F": "direct", "P_F": "portfolio"}
EURO_AREA = "G163"
EURO_ADOPTION: Mapping[str, tuple[str, float]] = {
    "AUT": ("1999-01", 13.7603),
    "BEL": ("1999-01", 40.3399),
    "DEU": ("1999-01", 1.95583),
    "ESP": ("1999-01", 166.386),
    "FIN": ("1999-01", 5.94573),
    "FRA": ("1999-01", 6.55957),
    "IRL": ("1999-01", 0.787564),
    "ITA": ("1999-01", 1936.27),
    "LUX": ("1999-01", 40.3399),
    "NLD": ("1999-01", 2.20371),
    "PRT": ("1999-01", 200.482),
    "GRC": ("2001-01", 340.750),
    "SVN": ("2007-01", 239.640),
    "CYP": ("2008-01", 0.585274),
    "MLT": ("2008-01", 0.429300),
    "SVK": ("2009-01", 30.1260),
    "EST": ("2011-01", 15.6466),
    "LVA": ("2014-01", 0.702804),
    "LTU": ("2015-01", 3.45280),
    "HRV": ("2023-01", 7.53450),
}
"""Euro adoption (first month) and the irrevocable legacy units per euro (Council of the EU)."""
FLOW_YEARS = 15
"""A country's flow needs this many years of quarters (the protocol's data check for T19)."""
FLOW_START = np.datetime64("1995-01", "M")
"""T19's first quarter: the IMF quarterly GDP of most countries starts in 1995. Earlier quarters
exist for a few countries only, and under the date split they would push the training part back
to the 1960s and leave out most countries for lack of training targets. Inputs may still read
earlier quarters (a trailing mean at 1995-Q1 uses 1994)."""


# ---------------------------------------------------------------- T14 reader


def _xml(archive: zipfile.ZipFile, name: str) -> ElementTree.Element:
    info = archive.getinfo(name)
    if info.file_size > MAX_MEMBER_BYTES:
        raise DataError(f"{name}: larger than {MAX_MEMBER_BYTES} bytes")
    data = archive.read(info)
    if b"<!DOCTYPE" in data or b"<!ENTITY" in data:
        raise DataError(f"{name}: declares a DTD or entities, which an xlsx part never needs")
    # Entity expansion and external entities need a DTD, refused above; the file's SHA-256 has
    # also been checked against the download manifest.
    return ElementTree.fromstring(data)  # noqa: S314


def read_xlsx(payload: bytes) -> dict[str, list[dict[str, str | float]]]:
    """An xlsx workbook -> sheet name -> rows, each a {column letters: text or number} dict.

    Only the parts an xlsx file must have are read (workbook, its relations, shared strings and
    the sheets); the file's SHA-256 is checked against the download manifest before this runs.
    """
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = set(archive.namelist())
        strings: list[str] = []
        if "xl/sharedStrings.xml" in names:
            for item in _xml(archive, "xl/sharedStrings.xml").iter(f"{{{_SHEET_NS}}}si"):
                strings.append("".join(t.text or "" for t in item.iter(f"{{{_SHEET_NS}}}t")))
        targets = {
            r.get("Id"): str(r.get("Target")) for r in _xml(archive, "xl/_rels/workbook.xml.rels")
        }
        sheets: dict[str, list[dict[str, str | float]]] = {}
        for sheet in _xml(archive, "xl/workbook.xml").iter(f"{{{_SHEET_NS}}}sheet"):
            target = targets[sheet.get(f"{{{_REL_NS}}}id")].lstrip("/")
            path = target if target.startswith("xl/") else f"xl/{target}"
            rows = []
            for row in _xml(archive, path).iter(f"{{{_SHEET_NS}}}row"):
                cells: dict[str, str | float] = {}
                for cell in row.iter(f"{{{_SHEET_NS}}}c"):
                    letters = re.sub(r"\d", "", cell.get("r", ""))
                    value = cell.find(f"{{{_SHEET_NS}}}v")
                    inline = cell.find(f"{{{_SHEET_NS}}}is")
                    if cell.get("t") == "s" and value is not None and value.text is not None:
                        cells[letters] = strings[int(value.text)]
                    elif cell.get("t") == "inlineStr" and inline is not None:
                        cells[letters] = "".join(t.text or "" for t in inline.iter())
                    elif cell.get("t") == "str" and value is not None:
                        cells[letters] = value.text or ""
                    elif value is not None and value.text is not None:
                        cells[letters] = float(value.text)
                rows.append(cells)
            sheets[str(sheet.get("name"))] = rows
    return sheets


def _month_columns(rows: list[dict[str, str | float]]) -> dict[str, np.datetime64]:
    for cells in rows:
        found: dict[str, np.datetime64] = {}
        for letters, text in cells.items():
            if isinstance(text, str) and (match := _MONTH_LABEL.match(text.strip())):
                name, year = match.groups()
                if name in MONTHS:
                    found[letters] = np.datetime64(f"{year}-{MONTHS[name]:02d}", "M")
        if len(found) >= 6:
            return found
    raise DataError("a sheet has no row of month labels")


def read_mrts(payload: bytes) -> dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """The not adjusted block of every sheet -> {"sales": kind -> series, "total": {...}}.

    Kinds are the three-digit codes of `MAJOR_KINDS`; suppressed or unavailable cells ('(S)',
    '(NA)') are missing values.
    """
    pairs: dict[str, list[tuple[np.datetime64, float]]] = {}
    for name, rows in read_xlsx(payload).items():
        columns = _month_columns(rows)
        inside = False
        for cells in rows:
            label = str(cells.get("B", "")).strip()
            if label.upper() == "NOT ADJUSTED":
                inside = True
                continue
            if label.upper().startswith("ADJUSTED"):
                break
            if not inside:
                continue
            code = cells.get("A")
            if isinstance(code, float) and int(code) in MAJOR_KINDS:
                key = f"naics_{int(code)}"
            elif label == TOTAL_LABEL:
                key = "total"
            else:
                continue
            for letters, month in columns.items():
                value = cells.get(letters)
                number = value if isinstance(value, float) else float("nan")
                pairs.setdefault(key, []).append((month, number))
        if not inside:
            raise DataError(f"sheet {name}: no not adjusted block")
    out: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {"sales": {}, "total": {}}
    for key, items in pairs.items():
        try:
            series = ordered(items)
        except DataError as error:
            raise DataError(f"{key}: {error}") from error
        out["total" if key == "total" else "sales"][key] = series
    lacking = sorted(f"naics_{k}" for k in MAJOR_KINDS if f"naics_{k}" not in out["sales"])
    if lacking or not out["total"]:
        raise DataError(f"the workbook lacks {lacking or ['the total']}")
    return out


# ---------------------------------------------------------------- T14


T14_TIMING = {"sales": Timing("M"), "total": Timing("M"), "une": Timing("M"), "ffr": Timing("M")}
T14_CHANNELS = (
    Channel("dlog", "R", "100 x log change of sales this month, not adjusted (the target's past)"),
    Channel("perm_12", "E", "mean monthly log growth over 12 months (permanent-income proxy)"),
    Channel("perm_36", "E", "mean monthly log growth over 36 months (permanent-income proxy)"),
    Channel("month_sin", "E", "sine of the calendar month (seasonal term)", False),
    Channel("month_cos", "E", "cosine of the calendar month (seasonal term)", False),
    Channel("total_dlog", "E", "100 x log change of total retail and food services sales"),
    Channel("unemployment_change", "E", "change in the US unemployment rate this month (T02)"),
    Channel(
        "unemployment_known", "E", "1 where the US rate of this and the last month exist", False
    ),
    Channel(
        "policy_rate_change",
        "E",
        "change of the average effective federal funds rate this month, percentage points (T07)",
    ),
    Channel("policy_known", "E", "1 where the funds rate of this and the last month exist", False),
)


def raw_t14(data_dir: Path = DATA) -> Raw:
    mrts = read_mrts(checked_bytes(MRTS_FILE, data_dir))
    une = read_oecd(checked_bytes(UNEMPLOYMENT_FILE, data_dir), {"ADJUSTMENT": "Y"})
    from prometheus.selection.panels import rates

    funds = rates.read_h15(checked_bytes(rates.H15_FILE, data_dir), {rates.FED_FUNDS: "mean"})
    end = rates.last_whole_month(rates.H15_FILE)
    periods, values = funds[rates.FED_FUNDS]
    return {
        "sales": mrts["sales"],
        "total": mrts["total"],
        "une": {k: v for k, v in une.items() if k == "USA"},
        "ffr": {"US": (periods[periods <= end], values[periods <= end])},
    }


def series_t14(raw: Raw) -> list[Series]:
    periods_t, total = on_grid(*raw["total"]["total"], 1)
    total_dlog = (periods_t, 100.0 * theory.change(np.log(total), 1))
    if "USA" in raw["une"]:
        periods_u, rate = on_grid(*raw["une"]["USA"], 1)
        unemployment = (periods_u, theory.change(rate, 1))
    else:
        unemployment = (np.array([], dtype="datetime64[M]"), np.array([]))
    if raw.get("ffr", {}).get("US") is not None and len(raw["ffr"]["US"][0]):
        periods_f, funds = on_grid(*raw["ffr"]["US"], 1)
        policy = (periods_f, theory.change(funds, 1))
    else:
        policy = (np.array([], dtype="datetime64[M]"), np.array([]))
    out = []
    for kind, (p, v) in sorted(raw["sales"].items()):
        periods, sales = on_grid(p, v, 1)
        if len(periods) < 2:
            continue
        dlog = 100.0 * theory.change(np.log(sales), 1)
        sin, cos = theory.calendar(periods, "M")
        change, known = theory.with_flag(theory.same_period(unemployment, periods))
        policy_change, policy_known = theory.with_flag(theory.same_period(policy, periods))
        columns = [
            dlog,
            theory.rolling_mean(dlog, 12),
            theory.rolling_mean(dlog, 36),
            sin,
            cos,
            theory.same_period(total_dlog, periods),
            change,
            known,
            policy_change,
            policy_known,
        ]
        out.append(Series(kind, periods, np.column_stack(columns), dlog))
    return out


def build_t14(data_dir: Path = DATA) -> tuple[Panel, Raw]:
    raw = raw_t14(data_dir)
    panel = assemble(
        panel_id="T14",
        name="t14_retail",
        title="US retail sales by kind of business, next month's log change (Census MRTS, "
        "not adjusted)",
        frequency="M",
        series=series_t14(raw),
        channels=T14_CHANNELS,
        target_channel=0,
        sources=(MRTS_FILE, UNEMPLOYMENT_FILE, "frb_h15_release.zip"),
        seasonal=True,
        zero=True,
        timing=(
            "every kind of business of a month comes out in the same release, about two weeks "
            "after the month; the forecast for month t+1 is made then, when month t's US "
            "unemployment rate is already out",
            "the workbook holds the latest revision of every month; real-time vintages are not "
            "available (a stated limit)",
        ),
    )
    return panel, raw


# ---------------------------------------------------------------- T19 readers


def read_imf(
    payload: bytes, by_indicator: bool = False
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """An IMF SDMX CSV -> COUNTRY (or COUNTRY|INDICATOR) -> (periods, values); rows without a
    period or a value are skipped."""
    pairs: dict[str, list[tuple[np.datetime64, float]]] = {}
    for row in csv.DictReader(io.StringIO(payload.decode("utf-8-sig"))):
        if not row["TIME_PERIOD"] or not row["OBS_VALUE"]:
            continue
        key = f"{row['COUNTRY']}|{row['INDICATOR']}" if by_indicator else row["COUNTRY"]
        pairs.setdefault(key, []).append((period(row["TIME_PERIOD"]), float(row["OBS_VALUE"])))
    out = {}
    for key, items in pairs.items():
        try:
            out[key] = ordered(items)
        except DataError as error:
            raise DataError(f"{key}: {error}") from error
    return out


def euro_rates(
    rates: Mapping[str, tuple[np.ndarray, np.ndarray]],
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Every country's rate per dollar in the currency its GDP is reported in: for euro-area
    members, legacy rate / conversion rate before adoption and the euro area's rate after."""
    out = dict(rates)
    euro = rates.get(EURO_AREA)
    for country, (first, conversion) in EURO_ADOPTION.items():
        start = np.datetime64(first, "M")
        parts: list[tuple[np.datetime64, float]] = []
        if country in rates:
            periods, values = rates[country]
            before = periods < start
            parts.extend(zip(periods[before], values[before] / conversion, strict=True))
        if euro is not None:
            after = euro[0] >= start
            parts.extend(zip(euro[0][after], euro[1][after], strict=True))
        if parts:
            out[country] = ordered(parts)
    return out


# ---------------------------------------------------------------- T19


T19_TIMING = {
    "direct": Timing("Q"),
    "portfolio": Timing("Q"),
    "gdp": Timing("Q"),
    "er": Timing("Q"),
}
T19_CHANNELS = (
    Channel("flow", "R", "net flow this quarter, percent of the last four quarters' mean GDP"),
    Channel("mean_4", "E", "mean of the flow over the last four quarters (persistence)"),
    Channel("other", "E", "the country's other flow (direct or portfolio) this quarter"),
    Channel("other_known", "E", "1 where the other flow exists", False),
    Channel("global", "E", "median of the same flow over all countries this quarter (push factor)"),
    Channel(
        "gdp_growth", "E", "100 x log change of GDP in dollars over four quarters (pull factor)"
    ),
    Channel("fx_change", "E", "100 x log change of the rate per dollar over four quarters"),
    Channel("quarter_sin", "E", "sine of the quarter (flows and GDP are not adjusted)", False),
    Channel("quarter_cos", "E", "cosine of the quarter", False),
)


def raw_t19(data_dir: Path = DATA) -> Raw:
    bop = read_imf(checked_bytes(BOP_FILE, data_dir), by_indicator=True)
    raw: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {name: {} for name in FLOWS.values()}
    for key, series in bop.items():
        country, indicator = key.split("|")
        if indicator in FLOWS:
            raw[FLOWS[indicator]][country] = series
    raw["gdp"] = read_imf(checked_bytes(GDP_FILE, data_dir))
    raw["er"] = euro_rates(read_imf(checked_bytes(ER_FILE, data_dir)))
    return raw


def _ratios(raw: Raw) -> dict[str, dict[str, np.ndarray]]:
    """Per country: quarterly periods, GDP in dollars and each flow in percent of the trailing
    four-quarter mean of GDP in dollars."""
    out = {}
    for country in sorted(raw["gdp"]):
        if not is_country(country) or country not in raw["er"]:
            continue
        periods, gdp = on_grid(*raw["gdp"][country], 3)
        if len(periods) < 2:
            continue
        rate = theory.same_period(raw["er"][country], periods)
        with np.errstate(divide="ignore", invalid="ignore"):
            dollars = gdp / rate
        dollars[~(dollars > 0)] = np.nan
        scale = theory.rolling_mean(dollars, 4)
        parts = {"periods": periods, "dollars": dollars, "rate": rate}
        for flow in FLOWS.values():
            if country in raw[flow]:
                parts[flow] = 100.0 * theory.same_period(raw[flow][country], periods) / scale
            else:
                parts[flow] = np.full(len(periods), np.nan)
        out[country] = parts
    return out


def series_t19(raw: Raw) -> list[Series]:
    ratios = _ratios(raw)
    medians = {
        flow: theory.cross_section(
            {c: (r["periods"], r[flow]) for c, r in ratios.items()}, "median"
        )
        for flow in FLOWS.values()
    }
    out = []
    for country, parts in ratios.items():
        periods = parts["periods"]
        sin, cos = theory.calendar(periods, "Q")
        with np.errstate(divide="ignore", invalid="ignore"):
            growth = 100.0 * theory.change(np.log(parts["dollars"]), 4)
            fx = 100.0 * theory.change(np.log(parts["rate"]), 4)
        for flow, other_flow in (("direct", "portfolio"), ("portfolio", "direct")):
            own = parts[flow]
            if np.isfinite(own[periods >= FLOW_START]).sum() < 2:
                continue
            other, other_known = theory.with_flag(parts[other_flow])
            columns = [
                own,
                theory.rolling_mean(own, 4),
                other,
                other_known,
                theory.same_period(medians[flow], periods),
                growth,
                fx,
                sin,
                cos,
            ]
            keep = periods >= FLOW_START
            out.append(
                Series(
                    f"{country}_{flow}",
                    periods[keep],
                    np.column_stack(columns)[keep],
                    own[keep],
                )
            )
    return out


def build_t19(data_dir: Path = DATA) -> tuple[Panel, Raw]:
    raw = raw_t19(data_dir)
    minimum = 4 * FLOW_YEARS
    series = series_t19(raw)
    kept = [s for s in series if np.isfinite(s.target).sum() >= minimum]
    countries = {c for flow in FLOWS.values() for c in raw[flow]}
    names = {s.name for s in kept}
    excluded = {
        f"{c}_{flow}": (
            f"fewer than {FLOW_YEARS} years of quarters with the flow, GDP and the rate"
            if is_country(c)
            else "an aggregate, not a country"
        )
        for c in sorted(countries)
        for flow in FLOWS.values()
        if f"{c}_{flow}" not in names
    }
    panel = assemble(
        panel_id="T19",
        name="t19_capital_flows",
        title="Capital flows, next quarter's net direct and portfolio investment, percent of GDP "
        "(IMF)",
        frequency="Q",
        series=kept,
        channels=T19_CHANNELS,
        target_channel=0,
        sources=(BOP_FILE, GDP_FILE, ER_FILE),
        seasonal=True,
        excluded=excluded,
        timing=(
            f"target quarters start at {FLOW_START} (the IMF quarterly GDP of most countries "
            "starts in 1995)",
            "a quarter's balance of payments, GDP and mean exchange rate are used together; the "
            "forecast for quarter q+1 is made when quarter q's balance of payments is published "
            "(about three months after it ends), when its GDP is already out",
            "net flow = net acquisition of assets less net incurrence of liabilities (IMF BPM6)",
            "euro-area members: legacy rate divided by the irrevocable conversion rate before "
            "adoption, the euro area's rate after (their GDP is reported in euro throughout)",
        ),
    )
    return panel, raw


BUILDERS = {"T14": build_t14, "T19": build_t19}
SERIES = {"T14": series_t14, "T19": series_t19}
TIMINGS = {"T14": T14_TIMING, "T19": T19_TIMING}
