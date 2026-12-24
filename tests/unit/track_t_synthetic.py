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


# ---------------------------------------------------------------- Federal Reserve, BLS (T07, T08)


def _month_days(first: str, months: int, days: tuple[int, ...] = (5, 15, 27)) -> list[str]:
    start = np.datetime64(first, "M")
    return [f"{start + np.timedelta64(i, 'M')}-{d:02d}" for i in range(months) for d in days]


def h15_zip(first: str = "1985-01", months: int = 374) -> bytes:
    """A few observations a month per series in the H.15 SDMX layout; one 'ND' day per series,
    the 1-month bill starting late, the 20-year yield missing for three years."""
    from prometheus.selection.panels import rates

    parts = [
        '<?xml version="1.0" encoding="utf-8"?>',
        '<message:MessageGroup xmlns:message="urn:m" xmlns:frb="urn:f" xmlns:kf="urn:k">',
        "<frb:DataSet>",
    ]
    days = _month_days(first, months)
    extra = ("RIFSGFSM03_N.B", "H0.RIFSPPFM03_N.B", "RIFSPPFAAD90_N.B", "RIFSPBLP_N.B")
    for name in (*rates.MATURITIES, rates.FED_FUNDS, *extra):
        parts.append(f'<kf:Series SERIES_NAME="{name}" FREQ="9" UNIT="Percent">')
        level = 6.0 + RNG.normal(0, 0.5)
        for i, day in enumerate(days):
            level = max(0.05, level + RNG.normal(0, 0.08))
            late = (name == "RIFLGFCM01_N.B" and day < "2010-01") or (
                name == "RIFSPPFAAD90_N.B" and day < "1997-01"
            )
            hole = name == "RIFLGFCY20_N.B" and "1990-01" <= day < "1993-01"
            if late or hole:
                continue
            if i == 40:
                parts.append(f'<frb:Obs TIME_PERIOD="{day}" OBS_VALUE="-9999" OBS_STATUS="ND"/>')
                continue
            parts.append(f'<frb:Obs TIME_PERIOD="{day}" OBS_VALUE="{level:.3f}" OBS_STATUS="A"/>')
        parts.append("</kf:Series>")
    parts += ["</frb:DataSet>", "</message:MessageGroup>"]
    return _zip({"H15_data.xml": "\n".join(parts).encode(), "H15_struct.xml": b"<x/>"})


def gsw_csv(first: str = "1985-01", months: int = 374) -> bytes:
    """Notes, then the GSW header; long maturities are 'NA' in the first years."""
    from prometheus.selection.panels import rates

    lines = ["Notes line one", "Notes, line two", "", "Date," + ",".join(rates.GSW_COLUMNS)]
    for day in _month_days(first, months, (10, 26)):
        row = [day]
        for column in rates.GSW_COLUMNS:
            n = int(column[-2:]) if column.startswith("SVEN") else 0
            row.append("NA" if n > 10 and day < "1990-01" else f"{RNG.normal(4, 1):.4f}")
        lines.append(",".join(row))
    return ("\n".join(lines) + "\n").encode()


def _target_table(year: int, rows: list[tuple[str, str, str, str]]) -> str:
    body = "".join(
        f'<tr><td class="stub bold" scope="row">{d}</td><td class="stub">{up}</td>'
        f'<td class="stub">{down}</td><td class="stub">{level}</td></tr>'
        for d, up, down, level in rows
    )
    return (
        f"<h4>{year}</h4><div class='data-table'><table class='pubtables'><thead><tr>"
        "<th>Date</th><th>Increase</th><th>Decrease</th><th>Level (%)</th></tr></thead>"
        f"<tbody>{body}</tbody></table></div>"
    )


MONTH_NAMES = (
    "January February March April May June July August September October November December"
).split()


def target_pages(first_year: int = 1992, last_year: int = 2016) -> tuple[bytes, bytes]:
    """(archive to 2002, recent from 2003): random hikes and cuts, ranges from 2009, one
    '75-100' cut, and one date listed on both pages."""
    level = 5.0
    tables: dict[int, list[tuple[str, str, str, str]]] = {}
    for year in range(first_year, last_year + 1):
        rows = []
        for month in range(1, 13):
            draw = RNG.random()
            if year == first_year and month == 3:
                draw = 0.0
            if (year, month) == (2008, 12):
                draw = 0.15  # the wide cut
            if draw > 0.2:
                continue
            up = draw < 0.1
            points = 75 if (year, month) == (2008, 12) else 25
            level = max(0.25, level + (points if up else -points) / 100)
            if year >= 2009:
                shown = f"{level - 0.25:.2f}-{level:.2f}"
                up_cell, down_cell = (str(points), "0") if up else ("0", str(points))
            else:
                shown = f"{level:.2f}"
                up_cell, down_cell = (str(points), "...") if up else ("...", str(points))
            if points == 75:
                down_cell, shown = "75-100", f"0-{level:.2f}"
            rows.append((f"{MONTH_NAMES[month - 1]} {12 + month % 10}", up_cell, down_cell, shown))
        tables[year] = rows[::-1]
    archive = "".join(
        _target_table(y, tables[y]) for y in sorted(tables, reverse=True) if y <= 2002
    )
    recent = "".join(_target_table(y, tables[y]) for y in sorted(tables, reverse=True) if y > 2002)
    shared = _target_table(2003, tables[2003][-1:]) if tables[2003] else ""
    page = "<html><body>{}</body></html>"
    return page.format(archive + shared).encode(), page.format(recent).encode()


def fomc_history_zip(first_year: int = 1985, last_year: int = 2013) -> bytes:
    """Yearly pages: eight scheduled meetings (one across two months), plus an unscheduled
    meeting and a conference call that must be left out."""
    members = {}
    for year in range(first_year, last_year + 1):
        headings = [
            f"<h5>January 31-February 1 Meeting - {year}</h5>",
            f"<h5>March 2 (unscheduled) Meeting - {year}</h5>",
            f"<h5>April 4 Conference Call - {year}</h5>",
            *(f"<h5>{MONTH_NAMES[m]} 20-21 Meeting - {year}</h5>" for m in (2, 4, 5, 6, 8, 9, 11)),
        ]
        members[f"fomchistorical{year}.htm"] = ("<html>" + "".join(headings) + "</html>").encode()
    return _zip(members)


def fomc_calendar(years: Iterable[int] = range(2014, 2018)) -> bytes:
    parts = ["<html>"]
    for year in years:
        parts.append(
            f'<div class="panel-heading"><h4><a id="x">{year} FOMC Meetings</a></h4></div>'
        )
        for month, date in (
            ("Jan/Feb", "31-1"),
            ("March", "17-18*"),
            ("April", "28-29"),
            ("June", "16-17*"),
            ("July", "28-29"),
            ("August", "24 (notation vote)"),
            ("September", "16-17*"),
            ("October", "27-28"),
            ("December", "15-16*"),
        ):
            parts.append(
                f'<div class="row fomc-meeting"><div class="fomc-meeting__month col-xs-5">'
                f'<strong>{month}</strong></div><div class="fomc-meeting__date col-xs-4">'
                f"{date}</div></div>"
            )
    parts.append("</html>")
    return "".join(parts).encode()


def bls_cpi(first_year: int = 1975, last_year: int = 2015) -> bytes:
    import json

    level = 50.0
    data = []
    for year in range(first_year, last_year + 1):
        for month in range(1, 13):
            level *= 1 + RNG.normal(0.003, 0.002)
            value = "-" if (year, month) == (2005, 10) else f"{level:.3f}"
            data.append({"year": str(year), "period": f"M{month:02d}", "value": value})
        data.append({"year": str(year), "period": "M13", "value": "0"})
    response = {
        "status": "REQUEST_SUCCEEDED",
        "Results": {"series": [{"seriesID": "CUUR0000SA0", "data": data[::-1]}]},
    }
    return json.dumps([response]).encode()


def fdic_failures(first_year: int = 1960, last_year: int = 2016) -> bytes:
    """BankFind's JSON layout: failures (more in two crisis spells) and assistance transactions."""
    import json

    rows = []
    for year in range(first_year, last_year + 1):
        crisis = 1986 <= year <= 1992 or 2009 <= year <= 2011
        for _ in range(int(RNG.poisson(40 if crisis else 3))):
            month, day = int(RNG.integers(1, 13)), int(RNG.integers(1, 29))
            kind = "ASSISTANCE" if RNG.random() < 0.1 else "FAILURE"
            rows.append({"data": {"FAILDATE": f"{month}/{day}/{year}", "RESTYPE": kind}})
    return json.dumps({"meta": {"total": len(rows)}, "data": rows}).encode()


JST_COUNTRIES = ("AUS", "GBR", "USA")


def jst_dta(countries: Iterable[str] = JST_COUNTRIES, first: int = 1870, last: int = 2000) -> bytes:
    """The JST R6 layout as Stata 118 (written by pandas): one row per country-year, the
    variables the panels read, a few missing values and crisis starts about one year in 25."""
    import pandas as pd

    rng = np.random.default_rng(9)  # its own generator: test order cannot change it
    rows = []
    for iso in countries:
        level = {"rgdpmad": 1000.0, "cpi": 10.0, "gdp": 100.0, "tloans": 40.0, "hpnom": 50.0}
        debt = 0.4
        for year in range(first, last + 1):
            for key in level:
                level[key] *= float(np.exp(rng.normal(0.03, 0.05)))
            debt = max(0.05, debt + float(rng.normal(0.0, 0.03)))
            gdp = level["gdp"]
            rows.append(
                {
                    "year": year,
                    "country": {"AUS": "Australia", "GBR": "UK", "USA": "USA"}.get(iso, iso),
                    "iso": iso,
                    **level,
                    "crisisJST": float(rng.random() < 0.04),
                    "ca": gdp * float(rng.normal(0.0, 0.03)),
                    "debtgdp": debt,
                    "ltrate": float(rng.normal(5.0, 1.0)),
                    "revenue": gdp * 0.2,
                    "expenditure": gdp * float(rng.normal(0.21, 0.02)),
                }
            )
    frame = pd.DataFrame(rows)
    frame.loc[frame.sample(frac=0.03, random_state=1).index, "hpnom"] = np.nan
    frame.loc[(frame.year >= 1914) & (frame.year <= 1918), "tloans"] = np.nan
    frame.loc[frame.year == first + 40, "crisisJST"] = np.nan
    out = io.BytesIO()
    frame.to_stata(out, write_index=False, version=118)
    return out.getvalue()


def laeven_valencia(starts: Mapping[str, Iterable[int]] | None = None) -> bytes:
    """Table A1's layout: every JST country Laeven-Valencia list, with the given start years."""
    from prometheus.selection.panels import history

    chosen = starts or {"United States": (1988, 2007), "United Kingdom": (1991, 2007)}
    rows = []
    for name in history.LV_NAMES.values():
        for year in chosen.get(name, (1992,)):
            rows.append({"country": name, "start": str(year), "end": str(year + 2)})
    return _csv(rows)


def credit_cards(n: int = 600) -> bytes:
    """The UCI credit-card file's layout, zipped; default depends on late payments."""
    header = ["ID", "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"]
    header += ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    header += [f"BILL_AMT{i}" for i in range(1, 7)] + [f"PAY_AMT{i}" for i in range(1, 7)]
    header += ["default.payment.next.month"]
    lines = [",".join(header)]
    rng = np.random.default_rng(11)
    for i in range(n):
        status = [int(rng.choice([-2, -1, 0, 0, 1, 2])) for _ in range(6)]
        bills = [float(rng.integers(-500, 50000)) for _ in range(6)]
        bills[2] = 0.0 if i % 7 == 0 else bills[2]
        paid = [float(rng.integers(0, 20000)) for _ in range(6)]
        late = status[0] >= 1
        label = int(rng.random() < (0.5 if late else 0.15))
        row = [i + 1, 50000 + 10000 * int(rng.integers(0, 20)), int(rng.integers(1, 3))]
        row += [int(rng.integers(0, 7)), int(rng.integers(0, 4)), int(rng.integers(21, 70))]
        lines.append(",".join(str(x) for x in [*row, *status, *bills, *paid, label]))
    return _zip({"UCI_Credit_Card.csv": ("\n".join(lines) + "\n").encode()})


def sentiment_zip(n: int = 300) -> bytes:
    """The Kaggle sentiment file's layout: sentences with a class, one exact duplicate with the
    same class and two negative/neutral conflicts (as in the real file)."""
    rng = np.random.default_rng(13)
    words = {
        "negative": ("loss", "decline", "weak"),
        "neutral": ("company", "said", "report"),
        "positive": ("gain", "strong", "growth"),
    }
    rows = []
    for i in range(n):
        label = str(rng.choice(["negative", "neutral", "neutral", "positive"]))
        rows.append(
            {"Sentence": f"The {rng.choice(words[label])} item {i} may", "Sentiment": label}
        )
    rows.append(dict(rows[0]))
    for j in (1, 2):
        rows.append({"Sentence": f"Conflict {j}", "Sentiment": "negative"})
        rows.append({"Sentence": f"Conflict {j}", "Sentiment": "neutral"})
    return _zip({"data.csv": _csv(rows)})


def lm_dictionary() -> bytes:
    """The Loughran-McDonald master dictionary's layout (years added; a negative year: removed)."""
    head = (
        "Word,Seq_num,Negative,Positive,Uncertainty,Litigious,Strong_Modal,Weak_Modal,Constraining"
    )
    rows = [
        "LOSS,1,2009,0,0,0,0,0,0",
        "DECLINE,2,2009,0,0,0,0,0,0",
        "GAIN,3,0,2009,0,0,0,0,0",
        "STRONG,4,0,-2020,0,0,0,0,0",
        "MAY,5,0,0,2009,0,0,2009,0",
        "COMPANY,6,0,0,0,0,0,0,0",
    ]
    return ("\n".join([head, *rows]) + "\n").encode()


def french_daily(first: str = "1990-06-01", days: int = 2400) -> tuple[bytes, bytes]:
    """The arena's daily portfolio file (percent returns; regions blank before 1990-07-02) and
    its digest manifest."""
    import hashlib
    import json

    from prometheus.arena.v2 import sources

    rng = np.random.default_rng(17)
    names = [*sources.REGIONS, *sources.INDUSTRIES]
    lines = [",".join(["date", *names, "rf"])]
    start = np.datetime64(first, "D")
    volatility = 1.0
    for d in range(days):
        day = start + np.timedelta64(d, "D")
        if day.astype(object).weekday() >= 5:
            continue
        volatility = float(np.clip(0.94 * volatility + 0.06 * rng.uniform(0.3, 2.5), 0.3, 3.0))
        late = day < np.datetime64("1990-07-02", "D")
        values = [
            "" if late and name in sources.REGIONS else f"{rng.normal(0.03, volatility):.4f}"
            for name in names
        ]
        lines.append(",".join([str(day), *values, "0.01"]))
    payload = ("\n".join(lines) + "\n").encode()
    manifest = json.dumps({sources.DAILY_FILE: hashlib.sha256(payload).hexdigest()}).encode()
    return payload, manifest
