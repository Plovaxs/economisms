"""The second arena's data: downloading, parsing, the eligibility rule and the digest check.

Nothing here reaches a network: the transport is a stand-in that answers with small files made in
the test, laid out as the BIS and the French data library lay theirs out."""

from __future__ import annotations

import io
import json
import zipfile
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from prometheus.arena.v2 import sources


def _bis(skip: dict[str, set[str]] | None = None, start: dict[str, str] | None = None) -> bytes:
    """A BIS SDMX CSV: an index that grows 0.2% a month for every country."""
    skip, start = skip or {}, start or {}
    lines = ["REF_AREA,TIME_PERIOD,OBS_VALUE"]
    for area in sources.COUNTRIES:
        level = 100.0
        for month in sources._months(date(1970, 1, 1), sources.END_MONTH):
            level *= 1.002
            label = f"{month:%Y-%m}"
            if label in skip.get(area, set()) or label < start.get(area, "1970-01"):
                continue
            lines.append(f"{area},{label},{level!r}")
    return "\n".join(lines).encode()


def _zip(
    columns: list[str], rows: list[list[float]], days: list[date], *, extra: str = ""
) -> bytes:
    """A French-library daily zip: notes, the header, the rows, then a second block."""
    text = "This file was created by a test\n\n"
    text += "," + ",".join(columns) + "\n"
    for day, row in zip(days, rows, strict=True):
        text += f"{day:%Y%m%d}," + ",".join(f"{v:.2f}" for v in row) + "\n"
    text += "\nAverage Equal Weighted Returns -- Daily\n," + ",".join(columns) + "\n"
    text += f"{days[0]:%Y%m%d}," + ",".join("1.00" for _ in columns) + "\n" + extra
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("data.CSV", text)
    return buffer.getvalue()


def _days() -> list[date]:
    out, day = [], date(1990, 1, 1)
    while day <= date(2026, 12, 31):
        if day.weekday() < 5:
            out.append(day)
        day += timedelta(days=1)
    return out


class _Fake:
    def __init__(self, bis: bytes) -> None:
        days = _days()
        factors = ["Mkt-RF", "SMB", "HML", "RF"]
        rows = [[0.1 + (i % 7) / 10, 0.0, 0.0, 0.01] for i in range(len(days))]
        rows[3][0] = -99.99  # a missing day
        industries = [name.title() for name in sources.INDUSTRIES]
        self.answers: dict[str, bytes] = {"BIS": bis}
        for archive in (*sources.REGIONS.values(), sources.US_FACTORS_ZIP):
            self.answers[archive] = _zip(factors, rows, days)
        self.answers[sources.INDUSTRY_ZIP] = _zip(
            industries, [[0.2 + (i % 5) / 10] * 12 for i in range(len(days))], days
        )
        self.urls: list[str] = []

    def get(self, url: str, params: dict[str, str] | None = None) -> Any:
        self.urls.append(url)
        key = "BIS" if "stats.bis.org" in url else url.rsplit("/", 1)[-1]
        return SimpleNamespace(body=self.answers[key])


def test_a_download_writes_the_files_their_metadata_and_a_manifest(tmp_path: Path) -> None:
    fake = _Fake(_bis())
    summary = sources.fetch_all(tmp_path, transport=fake, today=date(2026, 12, 16))  # type: ignore[arg-type]
    assert summary["countries"] == list(sources.COUNTRIES) and summary["dropped"] == {}
    assert summary["cpi_rows"] == 681
    assert all(host in " ".join(fake.urls) for host in sources.ALLOWED_HOSTS)
    manifest = json.loads((tmp_path / sources.MANIFEST).read_text(encoding="utf-8"))
    assert set(manifest) == {
        sources.CPI_FILE,
        sources.CPI_FILE.replace(".csv", ".meta.json"),
        sources.DAILY_FILE,
        sources.DAILY_FILE.replace(".csv", ".meta.json"),
    }
    rows = sources.read_checked(sources.DAILY_FILE, tmp_path)
    assert rows[0][0] == "date" and "rf" in rows[0] and "nodur" in rows[0]
    meta = json.loads((tmp_path / "bis_cpi_index_monthly.meta.json").read_text(encoding="utf-8"))
    assert meta["downloaded_at"] == "2026-12-16" and "NOT point-in-time" in meta["point_in_time"]
    # the missing day (-99.99) is left out, not read as a return
    market = rows[0].index("japan")
    assert sum(1 for r in rows[1:] if r[market] == "") >= 1


def test_a_country_that_breaks_the_rule_is_dropped_and_named(tmp_path: Path) -> None:
    fake = _Fake(_bis(skip={"DE": {"1999-06"}}, start={"CL": "1980-01"}))
    summary = sources.fetch_all(tmp_path, transport=fake, today=date(2026, 12, 16))  # type: ignore[arg-type]
    dropped = summary["dropped"]
    assert isinstance(dropped, dict)
    assert dropped["DE"].startswith("1 missing month") and dropped["CL"].startswith("starts 1980")
    assert "DE" not in summary["countries"]  # type: ignore[operator]


def test_the_eligibility_rule_names_each_way_to_fail() -> None:
    full = {m: 100.0 for m in sources._months(date(1970, 1, 1), sources.END_MONTH)}
    table = {
        "AT": full,
        "BE": {m: v for m, v in full.items() if m >= date(1976, 1, 1)},
        "CA": {m: v for m, v in full.items() if m <= date(2026, 3, 1)},
        "CH": {m: v for m, v in full.items() if m != date(2000, 1, 1)},
    }
    kept, dropped = sources.eligible_countries(table)
    assert kept == ["AT"]
    assert dropped["BE"] == "starts 1976-01" and dropped["CA"] == "ends 2026-03"
    assert dropped["CH"].startswith("1 missing month(s), first 2000-01")
    assert dropped["DE"] == "no data"


def test_a_bis_file_that_is_wrong_is_refused() -> None:
    ok = b"REF_AREA,TIME_PERIOD,OBS_VALUE\nAT,2000-01,100\nAT,2000-02,\nAT,2000-03,NaN\n"
    assert sources.parse_bis_cpi(ok) == {"AT": {date(2000, 1, 1): 100.0}}
    with pytest.raises(sources.DataError, match="non-positive"):
        sources.parse_bis_cpi(b"REF_AREA,TIME_PERIOD,OBS_VALUE\nAT,2000-01,-1\n")
    with pytest.raises(sources.DataError, match="duplicate"):
        sources.parse_bis_cpi(b"REF_AREA,TIME_PERIOD,OBS_VALUE\nAT,2000-01,1\nAT,2000-01,2\n")
    with pytest.raises(sources.DataError, match="no observations"):
        sources.parse_bis_cpi(b"REF_AREA,TIME_PERIOD,OBS_VALUE\n")


def test_a_french_file_is_read_to_its_first_block_and_missing_values_become_nan() -> None:
    days = [date(2000, 1, 3), date(2000, 1, 4)]
    header, rows = sources.parse_french_daily(
        _zip(["Mkt-RF", "RF"], [[1.0, 0.01], [-99.99, 0.01]], days)
    )
    assert header == ["Mkt-RF", "RF"]
    assert rows[days[0]] == [1.0, 0.01]
    assert rows[days[1]][0] != rows[days[1]][0]  # NaN
    assert len(rows) == 2  # the equal-weighted block is not read


def test_a_french_file_that_is_wrong_is_refused() -> None:
    def archive(text: str, names: tuple[str, ...] = ("a.csv",)) -> bytes:
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as z:
            for name in names:
                z.writestr(name, text)
        return buffer.getvalue()

    with pytest.raises(sources.DataError, match="one CSV"):
        sources.parse_french_daily(archive(",A\n", ("a.csv", "b.csv")))
    with pytest.raises(sources.DataError, match="no daily rows"):
        sources.parse_french_daily(archive("notes\n,A\n"))
    with pytest.raises(sources.DataError, match="values for"):
        sources.parse_french_daily(archive(",A,B\n20000103,1.0\n"))
    with pytest.raises(sources.DataError, match="duplicate day"):
        sources.parse_french_daily(archive(",A\n20000103,1.0\n20000103,2.0\n"))


def test_a_download_with_other_industry_columns_is_refused(tmp_path: Path) -> None:
    fake = _Fake(_bis())
    days = _days()
    fake.answers[sources.INDUSTRY_ZIP] = _zip(["Wrong", "Names"], [[0.1, 0.1]] * len(days), days)
    with pytest.raises(sources.DataError, match="unexpected industry columns"):
        sources.fetch_all(tmp_path, transport=fake, today=date(2026, 12, 16))  # type: ignore[arg-type]


def test_a_stored_file_that_changed_is_refused(tmp_path: Path) -> None:
    fake = _Fake(_bis())
    sources.fetch_all(tmp_path, transport=fake, today=date(2026, 12, 16))  # type: ignore[arg-type]
    path = tmp_path / sources.CPI_FILE
    path.write_text(path.read_text(encoding="utf-8") + "extra\n", encoding="utf-8")
    with pytest.raises(sources.DataError, match="does not match"):
        sources.read_checked(sources.CPI_FILE, tmp_path)
