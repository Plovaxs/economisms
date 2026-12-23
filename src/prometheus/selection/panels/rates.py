"""Track T panels T07 (interest rates) and T08 (monetary policy), from the Federal Reserve Board.

T07 forecasts next month's change in each constant-maturity Treasury yield (H.15, month-end
values). Its theory inputs are the Nelson-Siegel-Svensson level, slope and curvature of the
Gurkaynak-Sack-Wright curve, the expectations-hypothesis forward spread at the yield's own
maturity, and the gap between the federal funds rate and a Taylor (1993) rule.

T08 forecasts the direction of next month's change in the intended federal funds rate. The arena
scores binary outcomes only (Brier score), so the three classes (cut, hold, hike) are two panels
on the same months: T08_hike (1 if the intended rate rises during the month) and T08_cut (1 if it
falls); hold is the month with neither, and a three-class score is formed from the two
probabilities afterwards. The intended rate is published from 1990; months before the first
listed change are not used, because the record does not say whether they had one.

Every source is cut at the last whole month before it was downloaded (the download time is in
the data manifest), so a month still in progress never enters a panel.
"""

from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from collections.abc import Iterator, Mapping
from pathlib import Path
from xml.etree.ElementTree import iterparse

import numpy as np

from prometheus.selection.panels import core, theory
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
    zip_member,
)
from prometheus.selection.panels.macro import UNEMPLOYMENT_FILE, read_bls, read_oecd

H15_FILE = "frb_h15_release.zip"
GSW_FILE = "frb_gsw_zero_coupon_daily.csv"
TARGET_FILES = ("frb_fomc_target_changes_archive.htm", "frb_fomc_target_changes_recent.htm")
CALENDAR_FILE = "frb_fomc_calendars_recent.htm"
HISTORY_FILE = "frb_fomc_historical_pages.zip"
CPI_FILE = "bls_cpi_u_nsa_1913_2025.json"
CPI_SERIES = "CUUR0000SA0"

MATURITIES: Mapping[str, tuple[str, float]] = {
    "RIFLGFCM01_N.B": ("1m", 1 / 12),
    "RIFLGFCM03_N.B": ("3m", 0.25),
    "RIFLGFCM06_N.B": ("6m", 0.5),
    "RIFLGFCY01_N.B": ("1y", 1.0),
    "RIFLGFCY02_N.B": ("2y", 2.0),
    "RIFLGFCY03_N.B": ("3y", 3.0),
    "RIFLGFCY05_N.B": ("5y", 5.0),
    "RIFLGFCY07_N.B": ("7y", 7.0),
    "RIFLGFCY10_N.B": ("10y", 10.0),
    "RIFLGFCY20_N.B": ("20y", 20.0),
    "RIFLGFCY30_N.B": ("30y", 30.0),
}
FED_FUNDS = "RIFSPFF_N.B"
# Treasury computed no 30-year constant maturity from 2002-02-18 to 2006-02-09; the H.15 archive
# still carries values there (an estimate from the 20-year yield), so those month ends are missing.
NOT_COMPUTED: Mapping[str, tuple[str, str]] = {"30y": ("2002-02", "2006-01")}
YEARS_OF = {label: years for label, years in MATURITIES.values()}
GSW_COLUMNS = (
    "BETA0",
    "BETA1",
    "BETA2",
    *(f"SVENY{n:02d}" for n in range(1, 31)),
    *(f"SVENF{n:02d}" for n in range(1, 31)),
)
TAYLOR_NEUTRAL_RATE = 2.0
TAYLOR_INFLATION_TARGET = 2.0
OKUN = 2.0
NATURAL_RATE_MONTHS = 120
NATURAL_RATE_MINIMUM = 108
MONTHS = {
    m: i + 1
    for i, m in enumerate(
        ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
    )
}
_EMPTY = (np.array([], dtype="datetime64[M]"), np.array([], dtype=float))


# ---------------------------------------------------------------- download cut


def last_whole_month(name: str, manifest: Path | None = None) -> np.datetime64:
    """The month before the one in which `name` was downloaded."""
    files = json.loads((manifest or core.DATA_MANIFEST).read_text(encoding="utf-8"))["files"]
    fetched = files.get(name, {}).get("fetched")
    if not fetched:
        raise DataError(f"{name}: the manifest has no download time")
    return np.datetime64(str(fetched)[:7], "M") - np.timedelta64(1, "M")


def _clip(
    source: tuple[np.ndarray, np.ndarray], end: np.datetime64
) -> tuple[np.ndarray, np.ndarray]:
    keep = source[0] <= end
    return source[0][keep], source[1][keep]


# ---------------------------------------------------------------- readers


def _monthly(
    days: list[np.datetime64], values: list[float], how: str
) -> tuple[np.ndarray, np.ndarray]:
    """Daily observations -> month-end value (`last`) or monthly mean (`mean`)."""
    if not days:
        return _EMPTY
    d = np.array(days, dtype="datetime64[D]")
    v = np.array(values, dtype=float)
    order = np.argsort(d, kind="stable")
    d, v = d[order], v[order]
    months = d.astype("datetime64[M]")
    unique, start = np.unique(months, return_index=True)
    stop = np.append(start[1:], len(months))
    out = [
        v[a:b][-1] if how == "last" else float(np.mean(v[a:b]))
        for a, b in zip(start, stop, strict=True)
    ]
    return unique, np.array(out, dtype=float)


def read_h15(payload: bytes, wanted: Mapping[str, str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The H.15 SDMX archive -> series name -> monthly series; `wanted` maps a series name to
    `last` (month-end value) or `mean` (monthly mean). Observations whose status is not 'A'
    (available) are missing ('ND' carries a placeholder value)."""
    data = zip_member(payload, "H15_data.xml")
    if b"<!DOCTYPE" in data[:4096] or b"<!ENTITY" in data[:4096]:
        raise DataError("H15_data.xml declares a document type")
    days: dict[str, list[np.datetime64]] = {name: [] for name in wanted}
    values: dict[str, list[float]] = {name: [] for name in wanted}
    current: str | None = None
    # The archive is checked against its recorded SHA-256 and refused if it declares a document
    # type or entities (defusedxml is not installed; the standard parser expands no external
    # entities).
    for event, element in iterparse(io.BytesIO(data), events=("start", "end")):  # noqa: S314
        tag = element.tag.rsplit("}", 1)[-1]
        if event == "start" and tag == "Series":
            name = element.attrib.get("SERIES_NAME")
            current = name if name in wanted else None
        elif event == "end" and tag == "Obs":
            if current is not None and element.attrib.get("OBS_STATUS") == "A":
                days[current].append(np.datetime64(element.attrib["TIME_PERIOD"], "D"))
                values[current].append(float(element.attrib["OBS_VALUE"]))
            element.clear()
        elif event == "end" and tag == "Series":
            element.clear()
    missing = [name for name in wanted if not days[name]]
    if missing:
        raise DataError(f"H.15 lacks {missing}")
    return {name: _monthly(days[name], values[name], how) for name, how in wanted.items()}


def read_gsw(payload: bytes) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The GSW table (a few lines of notes, then a header starting 'Date') -> column -> month-end
    values ('NA' is missing)."""
    lines = payload.decode("utf-8").splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith("Date,")), None)
    if start is None:
        raise DataError("the GSW file has no header row")
    reader = csv.DictReader(lines[start:])
    days: dict[str, list[np.datetime64]] = {c: [] for c in GSW_COLUMNS}
    values: dict[str, list[float]] = {c: [] for c in GSW_COLUMNS}
    for row in reader:
        day = np.datetime64(row["Date"], "D")
        for column in GSW_COLUMNS:
            text = (row.get(column) or "NA").strip()
            if text != "NA":
                days[column].append(day)
                values[column].append(float(text))
    return {c: _monthly(days[c], values[c], "last") for c in GSW_COLUMNS}


def _cells(row: str) -> list[str]:
    return [
        re.sub(r"<[^>]+>|&nbsp;|\s+", " ", cell).strip()
        for cell in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)
    ]


def _points(text: str) -> int:
    numbers = [int(n) for n in re.findall(r"\d+", text)]
    return max(numbers) if numbers else 0


def read_target_changes(pages: list[bytes]) -> list[tuple[np.datetime64, int, float]]:
    """The intended-rate tables -> (day, signed change in basis points, upper level after it).

    Each year is a heading followed by a table of Date, Increase, Decrease and Level (%); a range
    level ('a-b') keeps its upper bound, and a range of points ('75-100') its larger end."""
    found: dict[np.datetime64, tuple[int, float]] = {}
    for page in pages:
        text = page.decode("utf-8")
        year: int | None = None
        pattern = r"<h[2-5][^>]*>\s*(\d{4})\s*</h[2-5]>|<tr[^>]*>(.*?)</tr>"
        for match in re.finditer(pattern, text, re.S):
            if match.group(1):
                year = int(match.group(1))
                continue
            cells = _cells(match.group(2))
            if len(cells) != 4 or year is None:
                continue
            date = re.match(r"([A-Za-z]+)\.?\s+(\d{1,2})", cells[0])
            levels = re.findall(r"\d+\.\d+|\d+", cells[3])
            if date is None or not levels:
                continue
            month = MONTHS.get(date.group(1)[:3].lower())
            if month is None:
                raise DataError(f"unknown month in a target table: {date.group(1)!r}")
            day = np.datetime64(f"{year}-{month:02d}-{int(date.group(2)):02d}", "D")
            change = _points(cells[1]) - _points(cells[2])
            entry = (change, float(levels[-1]))
            if day in found and found[day] != entry:
                raise DataError(f"two different target changes on {day}")
            found[day] = entry
    if not found:
        raise DataError("no target change found")
    return [(day, *found[day]) for day in sorted(found)]


def _meeting_end(text: str, year: int) -> np.datetime64 | None:
    """'January 31-February 1' or 'January 30-31' -> the last day (the decision day)."""
    names = re.findall(r"[A-Za-z]+", text)
    days = re.findall(r"\d{1,2}", text)
    months = [MONTHS[n[:3].lower()] for n in names if n[:3].lower() in MONTHS]
    if not months or not days:
        return None
    return np.datetime64(f"{year}-{months[-1]:02d}-{int(days[-1]):02d}", "D")


def _history_meetings(payload: bytes) -> Iterator[np.datetime64]:
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = sorted(archive.namelist())
    for name in names:
        year = int(re.sub(r"\D", "", name))
        text = zip_member(payload, name).decode("utf-8", errors="replace")
        for heading in re.findall(r"<h[3-5][^>]*>(.*?)</h[3-5]>", text, re.S):
            words = re.sub(r"<[^>]+>|\s+", " ", heading).strip()
            if "Meeting" not in words or "unscheduled" in words.lower():
                continue
            day = _meeting_end(words.split("Meeting")[0], year)
            if day is not None:
                yield day


def _calendar_meetings(payload: bytes) -> Iterator[np.datetime64]:
    text = payload.decode("utf-8")
    parts = re.split(r"(\d{4}) FOMC Meetings", text)
    for year, body in zip(parts[1::2], parts[2::2], strict=False):
        months = re.findall(r"fomc-meeting__month[^>]*>(.*?)</div>", body, re.S)
        dates = re.findall(r"fomc-meeting__date[^>]*>(.*?)</div>", body, re.S)
        for month, date in zip(months, dates, strict=True):
            m = re.sub(r"<[^>]+>|\s+", " ", month).strip()
            d = re.sub(r"<[^>]+>|\s+", " ", date).strip().lower()
            if "notation" in d or "unscheduled" in d:
                continue
            day = _meeting_end(f"{m} {d}", int(year))
            if day is not None:
                yield day


def read_meetings(history: bytes, calendar: bytes) -> list[np.datetime64]:
    """Decision days of scheduled FOMC meetings (unscheduled meetings, conference calls and
    notation votes are left out: they were not known in advance)."""
    days = sorted(set(_history_meetings(history)) | set(_calendar_meetings(calendar)))
    if not days:
        raise DataError("no FOMC meeting found")
    return days


# ---------------------------------------------------------------- shared monthly inputs


SHARED_TIMING = {
    "cmt": Timing("M"),
    "ffr": Timing("M"),
    "gsw": Timing("M"),
    "cpi": Timing("M", 1),
    "une": Timing("M", 1),
}
TAYLOR_DEFINITION = (
    "average effective federal funds rate this month minus a Taylor (1993) rule: 2 + inflation + "
    "0.5 x (inflation - 2) + 0.5 x output gap, the gap being -2 x (unemployment - its trailing "
    "10-year mean, at least 9 years known) (Okun); inflation is the 12-month log change of "
    "US CPI-U and both it and unemployment are last month's (published in this month)"
)


def _shared_raw(data_dir: Path) -> tuple[Raw, np.datetime64]:
    end = last_whole_month(H15_FILE)
    h15 = read_h15(
        checked_bytes(H15_FILE, data_dir),
        {**{name: "last" for name in MATURITIES}, FED_FUNDS: "mean"},
    )
    gsw = read_gsw(checked_bytes(GSW_FILE, data_dir))
    gsw_end = last_whole_month(GSW_FILE)
    cpi = read_bls(checked_bytes(CPI_FILE, data_dir)).get(CPI_SERIES, _EMPTY)
    une = read_oecd(checked_bytes(UNEMPLOYMENT_FILE, data_dir), {"ADJUSTMENT": "Y"})
    cmt = {MATURITIES[k][0]: _clip(v, end) for k, v in h15.items() if k in MATURITIES}
    for label, (first, last) in NOT_COMPUTED.items():
        periods, values = cmt[label]
        inside = (periods >= np.datetime64(first, "M")) & (periods <= np.datetime64(last, "M"))
        cmt[label] = (periods[~inside], values[~inside])
    raw: Raw = {
        "cmt": cmt,
        "ffr": {"US": _clip(h15[FED_FUNDS], end)},
        "gsw": {k: _clip(v, gsw_end) for k, v in gsw.items()},
        "cpi": {"US": cpi},
        "une": {k: v for k, v in une.items() if k == "USA"},
    }
    return raw, end


def _lagged(source: tuple[np.ndarray, np.ndarray], periods: np.ndarray) -> np.ndarray:
    """Last month's value, read in this month (NaN where there is none)."""
    return theory.same_period((source[0] + np.timedelta64(1, "M"), source[1]), periods)


def _grid(raw: Raw, source: str, entity: str) -> tuple[np.ndarray, np.ndarray]:
    found = raw[source].get(entity)
    if found is None or not len(found[0]):
        return _EMPTY
    return on_grid(found[0], found[1], 1)


def trailing_mean(x: np.ndarray, k: int, minimum: int) -> np.ndarray:
    """Mean of the known values among the k periods ending at t; NaN with fewer than `minimum`
    (one missing month, such as October 2025's unemployment rate, does not blank ten years)."""
    finite = np.isfinite(x)
    total = np.cumsum(np.concatenate([[0.0], np.where(finite, x, 0.0)]))
    count = np.cumsum(np.concatenate([[0], finite.astype(int)]))
    out = np.full(len(x), np.nan)
    for t in range(len(x)):
        a = max(0, t + 1 - k)
        n = count[t + 1] - count[a]
        if t + 1 >= k and n >= minimum:
            out[t] = (total[t + 1] - total[a]) / n
    return out


def _macro(raw: Raw, periods: np.ndarray) -> dict[str, np.ndarray]:
    """Inflation, unemployment and the Taylor gap as known at the end of each month."""
    p_cpi, cpi = _grid(raw, "cpi", "US")
    with np.errstate(invalid="ignore", divide="ignore"):
        inflation = 100.0 * theory.change(np.log(cpi), 12) if len(cpi) else cpi
    p_une, une = _grid(raw, "une", "USA")
    natural = trailing_mean(une, NATURAL_RATE_MONTHS, NATURAL_RATE_MINIMUM)
    pi = _lagged((p_cpi, inflation), periods)
    u = _lagged((p_une, une), periods)
    u_star = _lagged((p_une, natural), periods)
    p_ffr, ffr = _grid(raw, "ffr", "US")
    funds = theory.same_period((p_ffr, ffr), periods)
    rule = (
        TAYLOR_NEUTRAL_RATE + pi + 0.5 * (pi - TAYLOR_INFLATION_TARGET) - 0.5 * OKUN * (u - u_star)
    )
    return {
        "inflation": pi,
        "unemployment": u,
        "funds": funds,
        "taylor_gap": funds - rule,
        "inflation_change": pi - theory.lag(pi, 3),
        "unemployment_change": u - theory.lag(u, 3),
    }


# ---------------------------------------------------------------- T07


T07_TIMING = SHARED_TIMING
T07_CHANNELS = (
    Channel(
        "change", "R", "change of the month-end yield this month, basis points (the target's past)"
    ),
    Channel("level", "R", "month-end yield, percent"),
    Channel("nss_level", "E", "Nelson-Siegel-Svensson level (GSW beta0, month end)"),
    Channel("nss_slope", "E", "Nelson-Siegel-Svensson slope (GSW beta1, month end)"),
    Channel("nss_curvature", "E", "Nelson-Siegel-Svensson curvature (GSW beta2, month end)"),
    Channel("nss_known", "E", "1 where the GSW curve of the month exists", False),
    Channel(
        "forward_spread",
        "E",
        "GSW instantaneous forward rate minus zero-coupon yield at the yield's own maturity in "
        "whole years (at least 1): the expectations-hypothesis predictor of the yield's change",
    ),
    Channel("forward_known", "E", "1 where the GSW curve reaches that maturity", False),
    Channel("taylor_gap", "E", TAYLOR_DEFINITION),
    Channel("taylor_known", "E", "1 where inflation and unemployment are both known", False),
)


def raw_t07(data_dir: Path = DATA) -> Raw:
    return _shared_raw(data_dir)[0]


def series_t07(raw: Raw) -> list[Series]:
    out = []
    for label, years in sorted(YEARS_OF.items(), key=lambda kv: kv[1]):
        own = raw["cmt"].get(label)
        if own is None or len(own[0]) < 2:
            continue
        periods, level = on_grid(own[0], own[1], 1)
        change = 100.0 * theory.change(level, 1)
        n = max(1, round(years))

        def gsw(column: str, p: np.ndarray = periods) -> np.ndarray:
            return theory.same_period(raw["gsw"].get(column, _EMPTY), p)

        betas = np.column_stack([gsw("BETA0"), gsw("BETA1"), gsw("BETA2")])
        nss_known = np.isfinite(betas).all(axis=1)
        betas[~nss_known] = 0.0
        forward, forward_known = theory.with_flag(gsw(f"SVENF{n:02d}") - gsw(f"SVENY{n:02d}"))
        macro = _macro(raw, periods)
        gap, gap_known = theory.with_flag(macro["taylor_gap"])
        columns = [
            change,
            level,
            betas[:, 0],
            betas[:, 1],
            betas[:, 2],
            nss_known.astype(float),
            forward,
            forward_known,
            gap,
            gap_known,
        ]
        out.append(Series(label, periods, np.column_stack(columns), change))
    return out


def build_t07(data_dir: Path = DATA) -> tuple[Panel, Raw]:
    raw = raw_t07(data_dir)
    panel = assemble(
        panel_id="T07",
        name="t07_rates",
        title="US Treasury constant-maturity yields, next month's change of the month-end yield "
        "(Federal Reserve H.15)",
        frequency="M",
        series=series_t07(raw),
        channels=T07_CHANNELS,
        target_channel=0,
        sources=(H15_FILE, GSW_FILE, CPI_FILE, UNEMPLOYMENT_FILE),
        zero=True,
        timing=(
            "yields, the funds rate and the GSW curve of a month are known at its end, when the "
            "forecast for the next month is made",
            "CPI and unemployment of a month are published in the next month: the forecast made "
            "at the end of month t reads month t-1's",
            "CPI is held to December 2025 (whole years, so no month of the confirmatory "
            "protocol's prospective CPI window is fetched); later months have taylor_known = 0",
            "every source stops at the last whole month before its download",
            "the 30-year yield is missing from 2002-02 to 2006-01, when Treasury computed no "
            "30-year constant maturity (the archive's values there are estimates)",
        ),
    )
    return panel, raw


# ---------------------------------------------------------------- T08


T08_TIMING = {
    **SHARED_TIMING,
    "target": Timing("M"),
    "meetings": Timing("M", -1),
}
T08_CHANNELS = (
    Channel("hike", "R", "1 if the intended rate rose this month", False),
    Channel("cut", "R", "1 if the intended rate fell this month", False),
    Channel("change", "R", "net change of the intended rate this month, basis points"),
    Channel("level", "R", "intended rate at month end, percent (upper end of a range)"),
    Channel("months_since_change", "R", "months since the last change (capped at 36)"),
    Channel("taylor_gap", "E", TAYLOR_DEFINITION),
    Channel(
        "inflation_change", "E", "change of 12-month CPI inflation over the last 3 known months"
    ),
    Channel(
        "unemployment_change", "E", "change of the unemployment rate over the last 3 known months"
    ),
    Channel("macro_known", "E", "1 where the three inputs above are known", False),
    Channel("term_spread", "E", "10-year minus 3-month month-end Treasury yield"),
    Channel("spread_known", "E", "1 where both yields exist", False),
    Channel(
        "meeting_next",
        "E",
        "1 if a scheduled FOMC meeting decides in the next month (the schedule is published in "
        "advance)",
        False,
    ),
)
SINCE_CAP = 36


def raw_t08(data_dir: Path = DATA) -> Raw:
    raw, _ = _shared_raw(data_dir)
    end = last_whole_month(TARGET_FILES[1])
    changes = read_target_changes([checked_bytes(f, data_dir) for f in TARGET_FILES])
    months = np.array([d for d, _, _ in changes], dtype="datetime64[D]").astype("datetime64[M]")
    grid = np.arange(months[0], end + np.timedelta64(1, "M"))
    net = np.zeros(len(grid))
    level = np.full(len(grid), np.nan)
    for (_, points, after), month in zip(changes, months, strict=True):
        if month > end:
            continue
        i = int((month - grid[0]).astype(int))
        net[i] += points
        level[i] = after
    for i in range(1, len(level)):
        if np.isnan(level[i]):
            level[i] = level[i - 1]
    meetings = read_meetings(
        checked_bytes(HISTORY_FILE, data_dir), checked_bytes(CALENDAR_FILE, data_dir)
    )
    meeting_months = np.array(meetings, dtype="datetime64[D]").astype("datetime64[M]")
    m_grid = np.arange(meeting_months[0], meeting_months[-1] + np.timedelta64(1, "M"))
    scheduled = np.isin(m_grid, meeting_months).astype(float)
    return {
        **raw,
        "target": {"change": (grid, net), "level": (grid, level)},
        "meetings": {"scheduled": (m_grid, scheduled)},
    }


def _since(net: np.ndarray) -> np.ndarray:
    out = np.zeros(len(net))
    for i in range(len(net)):
        out[i] = 0.0 if net[i] != 0 else min(SINCE_CAP, (out[i - 1] if i else 0.0) + 1.0)
    return out


def series_t08(raw: Raw) -> dict[str, Series]:
    """The same months twice: target 'hike' and target 'cut'."""
    periods, net = raw["target"]["change"]
    if not len(periods):
        return {}
    _, level = raw["target"]["level"]
    hike = (net > 0).astype(float)
    cut = (net < 0).astype(float)
    macro = _macro(raw, periods)
    known = np.isfinite(
        macro["taylor_gap"] + macro["inflation_change"] + macro["unemployment_change"]
    )
    zero = np.zeros(len(periods))
    ten = theory.same_period(raw["cmt"].get("10y", _EMPTY), periods)
    three = theory.same_period(raw["cmt"].get("3m", _EMPTY), periods)
    spread, spread_known = theory.with_flag(ten - three)
    meetings = raw["meetings"]["scheduled"]
    next_meeting = theory.same_period((meetings[0] - np.timedelta64(1, "M"), meetings[1]), periods)
    columns = np.column_stack(
        [
            hike,
            cut,
            net,
            level,
            _since(net),
            np.where(known, macro["taylor_gap"], zero),
            np.where(known, macro["inflation_change"], zero),
            np.where(known, macro["unemployment_change"], zero),
            known.astype(float),
            spread,
            spread_known,
            next_meeting,
        ]
    )
    return {
        "hike": Series("US", periods, columns, hike),
        "cut": Series("US", periods, columns, cut),
    }


def _series_hike(raw: Raw) -> list[Series]:
    found = series_t08(raw)
    return [found["hike"]] if found else []


def _series_cut(raw: Raw) -> list[Series]:
    found = series_t08(raw)
    return [found["cut"]] if found else []


def _build_t08(direction: str, data_dir: Path) -> tuple[Panel, Raw]:
    raw = raw_t08(data_dir)
    own = (_series_hike if direction == "hike" else _series_cut)(raw)
    panel = assemble(
        panel_id=f"T08_{direction}",
        name=f"t08_{direction}",
        title="US monetary policy: does the intended federal funds rate "
        f"{'rise' if direction == 'hike' else 'fall'} next month (Federal Reserve)",
        frequency="M",
        series=own,
        channels=T08_CHANNELS,
        target_channel=None,
        kind="classification",
        sources=(*TARGET_FILES, HISTORY_FILE, CALENDAR_FILE, H15_FILE, CPI_FILE, UNEMPLOYMENT_FILE),
        zero=True,
        timing=(
            "a change of the intended rate is known on its day; the forecast for month t+1 is made "
            "at the end of month t",
            "the meeting schedule is taken as known one month ahead (the Committee publishes it "
            "for the year ahead); unscheduled meetings, calls and notation votes are not in it",
            "CPI and unemployment of a month are read in the next month; CPI is held to "
            "December 2025, so later months have macro_known = 0",
            "the intended rate is published from 1990: months before the first listed change are "
            "not used",
        ),
    )
    return panel, raw


def build_t08_hike(data_dir: Path = DATA) -> tuple[Panel, Raw]:
    return _build_t08("hike", data_dir)


def build_t08_cut(data_dir: Path = DATA) -> tuple[Panel, Raw]:
    return _build_t08("cut", data_dir)


BUILDERS = {"T07": build_t07, "T08_hike": build_t08_hike, "T08_cut": build_t08_cut}
SERIES = {"T07": series_t07, "T08_hike": _series_hike, "T08_cut": _series_cut}
TIMINGS = {"T07": T07_TIMING, "T08_hike": T08_TIMING, "T08_cut": T08_TIMING}
