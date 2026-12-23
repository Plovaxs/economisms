"""Small synthetic raw files in the layouts of the track T sources (panel group 2 and the Pink
Sheet that T01 also reads). No real data: every value is drawn from a seeded generator."""

from __future__ import annotations

import csv
import io
import zipfile
from collections.abc import Iterable, Mapping
from xml.sax.saxutils import escape

import numpy as np

from prometheus.selection.panels import accounts, markets

RNG = np.random.default_rng(7)


def _csv(rows: list[dict[str, str]]) -> bytes:
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def _zip(members: Mapping[str, bytes]) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        for name, payload in members.items():
            archive.writestr(name, payload)
    return out.getvalue()


# ---------------------------------------------------------------- FX and OECD


def fx_zip(first: str = "2000-01-03", days: int = 4700) -> bytes:
    """Business days with a random walk per currency, 'ND' on some days, HKD flat."""
    names = [f"{prefix} - X/US$" for prefix in markets.FX_CURRENCIES]
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["", "Time Serie", *names])
    levels = np.exp(RNG.normal(0.0, 1.0, len(names)))
    start = np.datetime64(first, "D")
    row = 0
    for d in range(days):
        day = start + np.timedelta64(d, "D")
        if day.astype(object).weekday() >= 5:
            continue
        levels *= np.exp(RNG.normal(0.0, 0.006, len(names)))
        cells = [f"{v:.5f}" for v in levels]
        cells[names.index("HONG KONG - X/US$")] = "7.80000"
        if row % 97 == 5:
            cells = ["ND"] * len(names)
        writer.writerow([str(row), str(day), *cells])
        row += 1
    return _zip({markets.FX_MEMBER: out.getvalue().encode()})


def _monthly(first: str, n: int) -> list[str]:
    start = np.datetime64(first, "M")
    return [str(start + np.timedelta64(i, "M")) for i in range(n)]


def oecd_rates(areas: Iterable[str] = ("USA", "EA20", "GBR", "JPN", "OECD")) -> bytes:
    rows = []
    for area in areas:
        rate = 3.0
        for month in _monthly("1995-01", 312):
            rate = max(0.0, rate + RNG.normal(0, 0.1))
            rows.append(
                {
                    "REF_AREA": area,
                    "MEASURE": "IR3TIB",
                    "TIME_PERIOD": month,
                    "OBS_VALUE": f"{rate:.3f}",
                }
            )
    return _csv(rows)


def oecd_cpi(areas: Iterable[str] = ("USA", "EA20", "GBR", "JPN", "CAN")) -> bytes:
    rows = []
    for area in areas:
        level = 80.0
        for month in _monthly("1990-01", 372):
            level *= float(np.exp(RNG.normal(0.002, 0.002)))
            rows.append(
                {
                    "REF_AREA": area,
                    "MEASURE": "CPI",
                    "EXPENDITURE": "_T",
                    "TIME_PERIOD": month,
                    "OBS_VALUE": f"{level:.3f}",
                }
            )
    return _csv(rows)


def unemployment(areas: Iterable[str] = ("USA",)) -> bytes:
    rows = []
    for area in areas:
        rate = 5.0
        for i, month in enumerate(_monthly("1990-01", 432)):
            rate = max(1.0, rate + RNG.normal(0, 0.1))
            rows.append(
                {
                    "REF_AREA": area,
                    "ADJUSTMENT": "Y",
                    "TIME_PERIOD": month,
                    "OBS_VALUE": "" if i == 300 else f"{rate:.2f}",
                }
            )
    return _csv(rows)


# ---------------------------------------------------------------- Pink Sheet


PINK_FULL = {
    "crude": "energy",
    "gas": "energy",
    "copper": "base_metals",
    "zinc": "base_metals",
    "wheat": "grains",
    "coffee": "beverages",
    "gold": "precious_metals",
}


def pink_zip(first: str = "1985-01", months: int = 372) -> bytes:
    """Full-history commodities, one that starts late and one with a zero price."""
    rows = []
    calendar = _monthly(first, months)
    for commodity, group in [*PINK_FULL.items(), ("late", "grains"), ("broken", "grains")]:
        price = 50.0
        for i, month in enumerate(calendar):
            price *= float(np.exp(RNG.normal(0.0, 0.05)))
            if commodity == "late" and i < 24:
                continue
            value = "0" if commodity == "broken" and i == 40 else f"{price:.4f}"
            rows.append(
                {
                    "month": f"{month}-01",
                    "commodity_id": commodity,
                    "commodity": commodity,
                    "group": group,
                    "unit": "$",
                    "price": value,
                    "mom_pct": "",
                    "yoy_pct": "",
                }
            )
    return _zip({markets.PINK_MEMBER: _csv(rows), "commodities.csv": b"commodity_id\n"})


# ---------------------------------------------------------------- Census workbook


_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_MONTH_NAMES = "Jan. Feb. Mar. Apr. May Jun. Jul. Aug. Sep. Oct. Nov. Dec.".split()


class _Strings:
    def __init__(self) -> None:
        self.items: list[str] = []

    def cell(self, ref: str, text: str) -> str:
        if text not in self.items:
            self.items.append(text)
        return f'<c r="{ref}" t="s"><v>{self.items.index(text)}</v></c>'


def _number(ref: str, value: float) -> str:
    return f'<c r="{ref}"><v>{value}</v></c>'


def mrts_xlsx(years: Iterable[int] = range(1995, 2013), suppressed: int = 2004) -> bytes:
    strings = _Strings()
    letters = [chr(ord("C") + i) for i in range(12)]
    levels = {code: 1000.0 + 10 * code for code in [0, *accounts.MAJOR_KINDS]}
    sheets: list[tuple[str, str]] = []
    for year in years:
        rows = [f'<row r="1">{strings.cell("A1", "Estimates of Monthly Retail")}</row>']
        header = [strings.cell(f"{c}5", f"{_MONTH_NAMES[i]} {year}") for i, c in enumerate(letters)]
        rows.append(f'<row r="5">{strings.cell("A5", "")}{"".join(header)}</row>')
        rows.append(f'<row r="6">{strings.cell("B6", "NOT ADJUSTED")}</row>')
        number = 7
        for code in [0, *accounts.MAJOR_KINDS]:
            label = accounts.TOTAL_LABEL if code == 0 else accounts.MAJOR_KINDS[code]
            cells = [strings.cell(f"B{number}", label)]
            if code:
                cells.insert(0, _number(f"A{number}", code))
            for i, c in enumerate(letters):
                levels[code] *= float(np.exp(RNG.normal(0.003, 0.02) + 0.05 * np.sin(i)))
                if code == 448 and year == suppressed and i == 3:
                    cells.append(strings.cell(f"{c}{number}", "(S)"))
                else:
                    cells.append(_number(f"{c}{number}", round(levels[code], 1)))
            rows.append(f'<row r="{number}">{"".join(cells)}</row>')
            number += 1
        rows.append(
            f'<row r="{number}">{strings.cell(f"A{number}", "4411,4412")}'
            f"{strings.cell(f'B{number}', 'Automobile dealers')}"
            f"{_number(f'C{number}', 1.0)}</row>"
        )
        number += 1
        rows.append(f'<row r="{number}">{strings.cell(f"B{number}", "ADJUSTED(2)")}</row>')
        number += 1
        rows.append(
            f'<row r="{number}">{_number(f"A{number}", 441)}{_number(f"C{number}", 99.0)}</row>'
        )
        body = f'<worksheet xmlns="{_NS}"><sheetData>{"".join(rows)}</sheetData></worksheet>'
        sheets.append((str(year), body))
    workbook = (
        f'<workbook xmlns="{_NS}" xmlns:r="http://schemas.openxmlformats.org/officeDocument/'
        '2006/relationships"><sheets>'
        + "".join(
            f'<sheet name="{name}" sheetId="{i + 1}" r:id="rId{i + 1}"/>'
            for i, (name, _) in enumerate(sheets)
        )
        + "</sheets></workbook>"
    )
    rels = (
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        + "".join(
            f'<Relationship Id="rId{i + 1}" Target="worksheets/sheet{i + 1}.xml"/>'
            for i in range(len(sheets))
        )
        + "</Relationships>"
    )
    shared = (
        f'<sst xmlns="{_NS}">'
        + "".join(f"<si><t>{escape(s)}</t></si>" for s in strings.items)
        + "</sst>"
    )
    members = {
        "xl/workbook.xml": workbook.encode(),
        "xl/_rels/workbook.xml.rels": rels.encode(),
        "xl/sharedStrings.xml": shared.encode(),
    }
    for i, (_, body) in enumerate(sheets):
        members[f"xl/worksheets/sheet{i + 1}.xml"] = body.encode()
    return _zip(members)


# ---------------------------------------------------------------- IMF


def _quarters(first_year: int, n: int) -> list[str]:
    return [f"{first_year + q // 4}-Q{q % 4 + 1}" for q in range(n)]


IMF_COUNTRIES = {"AAA": 1990, "BBB": 1990, "CCC": 1993, "DEU": 1991, "DDD": 2014}
"""Country -> first year of data; DDD has too few years."""


def imf_files() -> dict[str, bytes]:
    bop, gdp, er = [], [], []
    for country, first in IMF_COUNTRIES.items():
        quarters = _quarters(first, 4 * (2021 - first))
        level = 1000.0
        for i, quarter in enumerate(quarters):
            level *= float(np.exp(RNG.normal(0.01, 0.01)))
            gdp.append({"COUNTRY": country, "TIME_PERIOD": quarter, "OBS_VALUE": f"{level:.2f}"})
            for indicator in ("D_F", "P_F"):
                value = (
                    ""
                    if (country, i, indicator) == ("BBB", 30, "P_F")
                    else (f"{RNG.normal(0.5, 2.0) * level / 300:.3f}")
                )
                bop.append(
                    {
                        "COUNTRY": country,
                        "INDICATOR": indicator,
                        "TIME_PERIOD": quarter,
                        "OBS_VALUE": value,
                    }
                )
            if country == "DEU":
                if quarter < "1999-Q1":
                    er.append({"COUNTRY": "DEU", "TIME_PERIOD": quarter, "OBS_VALUE": "1.95583"})
            else:
                er.append(
                    {
                        "COUNTRY": country,
                        "TIME_PERIOD": quarter,
                        "OBS_VALUE": f"{np.exp(RNG.normal(0, 0.01)):.4f}",
                    }
                )
    for quarter in _quarters(1999, 88):
        er.append({"COUNTRY": "G163", "TIME_PERIOD": quarter, "OBS_VALUE": "1.0"})
        bop.append(
            {"COUNTRY": "G163", "INDICATOR": "D_F", "TIME_PERIOD": quarter, "OBS_VALUE": "1.0"}
        )
    bop.append({"COUNTRY": "AAA", "INDICATOR": "D_F", "TIME_PERIOD": "", "OBS_VALUE": ""})
    return {
        accounts.BOP_FILE: _csv(bop),
        accounts.GDP_FILE: _csv(gdp),
        accounts.ER_FILE: _csv(er),
    }
