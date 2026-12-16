"""The three new data sets of the second arena: download, parse, store, check.

Only `fetch_all` touches the network, through the repository's allow-listed transport. Everything a
model reads comes from the CSV files in `arena_v2_data/`, whose SHA-256 digests are checked on every
load.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import zipfile
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path

from prometheus.data_ingestion.egress_allowlist import (
    DEFAULT_INGESTION_ROUTING_TABLE,
    AllowlistedTransport,
)
from prometheus.data_ingestion.transport import HttpTransport, UrllibTransport

DATA_DIR = Path(__file__).resolve().parents[4] / "arena_v2_data"
MANIFEST = "MANIFEST.sha256.json"
END_MONTH = date(2026, 9, 1)

COUNTRIES = (
    "AT",
    "BE",
    "CA",
    "CH",
    "CL",
    "DE",
    "DK",
    "ES",
    "FI",
    "FR",
    "GB",
    "IT",
    "JP",
    "KR",
    "MX",
    "NL",
    "NO",
    "SE",
)
BIS_URL = "https://stats.bis.org/api/v2/data/dataflow/BIS/WS_LONG_CPI/1.0/M.{areas}.628"
BIS_LICENSE = (
    "BIS statistics, reuse permitted with the BIS cited as the source; no endorsement implied"
)
CPI_FILE = "bis_cpi_index_monthly.csv"

FRENCH_BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FRENCH_LICENSE = "Kenneth R. French Data Library (free for academic research use)"
REGIONS = {
    "japan": "Japan_3_Factors_Daily_CSV.zip",
    "europe": "Europe_3_Factors_Daily_CSV.zip",
    "asia_pacific_ex_japan": "Asia_Pacific_ex_Japan_3_Factors_Daily_CSV.zip",
}
INDUSTRY_ZIP = "12_Industry_Portfolios_daily_CSV.zip"
US_FACTORS_ZIP = "F-F_Research_Data_Factors_daily_CSV.zip"
INDUSTRIES = (
    "nodur",
    "durbl",
    "manuf",
    "enrgy",
    "chems",
    "buseq",
    "telcm",
    "utils",
    "shops",
    "hlth",
    "money",
    "other",
)
DAILY_FILE = "french_daily_total_returns.csv"
ALLOWED_HOSTS = frozenset({"stats.bis.org", "mba.tuck.dartmouth.edu"})


class DataError(ValueError):
    """A downloaded or stored file is not what it should be."""


def _digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def parse_bis_cpi(payload: bytes) -> dict[str, dict[date, float]]:
    """{area: {month: index level}} from the BIS SDMX CSV."""
    table: dict[str, dict[date, float]] = {}
    for row in csv.DictReader(io.StringIO(payload.decode("utf-8-sig"))):
        period, value = row["TIME_PERIOD"], row["OBS_VALUE"]
        if not value or value.lower() == "nan":
            continue
        month = date(int(period[:4]), int(period[5:7]), 1)
        level = float(value)
        if not math.isfinite(level) or level <= 0.0:
            raise DataError(f"BIS: non-positive index for {row['REF_AREA']} {period}")
        series = table.setdefault(row["REF_AREA"], {})
        if month in series:
            raise DataError(f"BIS: duplicate month for {row['REF_AREA']} {period}")
        series[month] = level
    if not table:
        raise DataError("BIS: no observations")
    return table


def parse_french_daily(payload: bytes) -> tuple[list[str], dict[date, list[float]]]:
    """(column names, {day: values in percent}) of the first block of a French daily CSV zip.

    Missing values (-99.99, -999) become NaN. The industry file holds value-weighted returns first
    and equal-weighted ones after; only the first block is read.
    """
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = [n for n in archive.namelist() if n.lower().endswith(".csv")]
        if len(names) != 1:
            raise DataError(f"expected one CSV in the zip, found {names}")
        text = archive.read(names[0]).decode("latin-1")
    header: list[str] = []
    rows: dict[date, list[float]] = {}
    for line in text.splitlines():
        cells = [c.strip() for c in line.split(",")]
        stamp = cells[0]
        if len(stamp) == 8 and stamp.isdigit():
            day = date(int(stamp[:4]), int(stamp[4:6]), int(stamp[6:]))
            values = [float(c) for c in cells[1 : len(header) + 1]]
            if len(values) != len(header):
                raise DataError(
                    f"French: {stamp} has {len(values)} values for {len(header)} columns"
                )
            if day in rows:
                raise DataError(f"French: duplicate day {stamp}")
            rows[day] = [math.nan if v <= -99.0 else v for v in values]
        elif rows:
            break
        elif len(cells) > 1 and stamp == "" and cells[1]:
            header = [c for c in cells[1:] if c]
    if not rows:
        raise DataError("French: no daily rows")
    return header, rows


def _write_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    path.write_text(buffer.getvalue(), encoding="utf-8")


def _months(first: date, last: date) -> list[date]:
    out, month = [], first
    while month <= last:
        out.append(month)
        month = date(month.year + month.month // 12, month.month % 12 + 1, 1)
    return out


def eligible_countries(
    table: Mapping[str, Mapping[date, float]],
) -> tuple[list[str], dict[str, str]]:
    """The protocol's rule: gap-free, starting by 1975-01 and reaching 2026-06. (kept, dropped)"""
    kept: list[str] = []
    dropped: dict[str, str] = {}
    for area in COUNTRIES:
        series = {
            m: v for m, v in table.get(area, {}).items() if date(1970, 1, 1) <= m <= END_MONTH
        }
        if not series:
            dropped[area] = "no data"
            continue
        first, last = min(series), max(series)
        gaps = [m for m in _months(first, last) if m not in series]
        if first > date(1975, 1, 1):
            dropped[area] = f"starts {first:%Y-%m}"
        elif last < date(2026, 6, 1):
            dropped[area] = f"ends {last:%Y-%m}"
        elif gaps:
            dropped[area] = f"{len(gaps)} missing month(s), first {gaps[0]:%Y-%m}"
        else:
            kept.append(area)
    return kept, dropped


def fetch_all(
    out: Path = DATA_DIR, *, transport: HttpTransport | None = None, today: date | None = None
) -> dict[str, object]:
    """Download the panels, write the CSV files, their metadata and the manifest. Returns a summary
    of sizes and date ranges: no value is printed or returned."""
    get = transport or AllowlistedTransport(
        inner=UrllibTransport(timeout=120.0),
        alert_routing_table=DEFAULT_INGESTION_ROUTING_TABLE,
        allowed_hosts=ALLOWED_HOSTS,
    )
    stamp = (today or date.today()).isoformat()
    out.mkdir(parents=True, exist_ok=True)

    url = BIS_URL.format(areas="+".join(COUNTRIES))
    raw = get.get(url, {"format": "csv", "startPeriod": "1970-01", "endPeriod": "2026-09"}).body
    table = parse_bis_cpi(raw)
    kept, dropped = eligible_countries(table)
    months = _months(date(1970, 1, 1), END_MONTH)
    _write_csv(
        out / CPI_FILE,
        ["month", *kept],
        [
            [f"{m:%Y-%m}", *[repr(table[a][m]) if m in table[a] else "" for a in kept]]
            for m in months
        ],
    )
    cpi_meta = {
        "source": "Bank for International Settlements, long consumer price series (WS_LONG_CPI)",
        "source_url": url,
        "license": BIS_LICENSE,
        "downloaded_at": stamp,
        "raw_sha256": {"bis_response.csv": _digest(raw)},
        "unit": "index level (BIS unit 628); not seasonally adjusted by this study",
        "countries": kept,
        "dropped_by_the_protocol_rule": dropped,
        "rows": len(months),
        "point_in_time": "NOT point-in-time: the latest revision, not the values first published",
    }

    digests: dict[str, str] = {}
    daily: dict[str, dict[date, float]] = {}
    for name, archive in {**REGIONS, "industries": INDUSTRY_ZIP, "us": US_FACTORS_ZIP}.items():
        body = get.get(FRENCH_BASE + archive, {}).body
        digests[archive] = _digest(body)
        header, rows = parse_french_daily(body)
        rows = {d: v for d, v in rows.items() if d < date(2026, 10, 1)}
        lower = [h.lower().replace("-", "_") for h in header]
        if name == "industries":
            if lower != list(INDUSTRIES):
                raise DataError(f"French: unexpected industry columns {header}")
            for j, industry in enumerate(INDUSTRIES):
                daily[industry] = {d: v[j] for d, v in rows.items() if not math.isnan(v[j])}
            continue
        market, rf = lower.index("mkt_rf"), lower.index("rf")
        if name == "us":
            daily["rf"] = {d: v[rf] for d, v in rows.items() if not math.isnan(v[rf])}
            continue
        daily[name] = {
            d: round(v[market] + v[rf], 6)
            for d, v in rows.items()
            if not (math.isnan(v[market]) or math.isnan(v[rf]))
        }
    columns = [*REGIONS, *INDUSTRIES, "rf"]
    days = sorted(set().union(*(daily[c] for c in columns)))
    _write_csv(
        out / DAILY_FILE,
        ["date", *columns],
        [
            [d.isoformat(), *[repr(daily[c][d]) if d in daily[c] else "" for c in columns]]
            for d in days
        ],
    )
    french_meta = {
        "source": "Kenneth R. French Data Library, daily factors and 12 industry portfolios",
        "source_url": FRENCH_BASE,
        "license": FRENCH_LICENSE,
        "downloaded_at": stamp,
        "raw_sha256": digests,
        "unit": "simple daily total return, percent; rf is the one-month US Treasury bill per day",
        "columns": columns,
        "rows": len(days),
        "ranges": {c: [min(daily[c]).isoformat(), max(daily[c]).isoformat()] for c in columns},
        "point_in_time": "NOT point-in-time: the library revises its returns",
    }

    for name, meta in ((CPI_FILE, cpi_meta), (DAILY_FILE, french_meta)):
        (out / name.replace(".csv", ".meta.json")).write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
        )
    files = sorted(p for p in out.iterdir() if p.name != MANIFEST)
    (out / MANIFEST).write_text(
        json.dumps({p.name: _digest(p.read_bytes()) for p in files}, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "countries": kept,
        "dropped": dropped,
        "cpi_rows": len(months),
        "daily_rows": len(days),
        "daily_ranges": french_meta["ranges"],
    }


def read_checked(name: str, data_dir: Path = DATA_DIR) -> list[list[str]]:
    """The rows of one stored CSV, after its digest has been checked against the manifest."""
    manifest = json.loads((data_dir / MANIFEST).read_text(encoding="utf-8"))
    payload = (data_dir / name).read_bytes()
    if manifest.get(name) != _digest(payload):
        raise DataError(f"{name}: does not match {MANIFEST}")
    return list(csv.reader(io.StringIO(payload.decode("utf-8"))))
