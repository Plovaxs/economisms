"""Track T panel group 2 (T04, T05, T06, T14, T19) and T01's commodity inputs, on synthetic data.

The layouts follow the real files (H.10 mirror, OECD SDMX CSV, Pink Sheet, Census workbook, IMF
SDMX CSV); every value comes from `track_t_synthetic`.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from prometheus.arena.v2 import problems
from prometheus.selection import panels
from prometheus.selection.panels import accounts, core, macro, markets, theory
from tests.unit import track_t_synthetic as synthetic


def _write(tmp_path: Path, files: dict[str, bytes], monkeypatch: pytest.MonkeyPatch) -> Path:
    data = tmp_path / "data"
    data.mkdir()
    listing = {}
    for name, payload in files.items():
        (data / name).write_bytes(payload)
        listing[name] = {
            "sha256": hashlib.sha256(payload).hexdigest(),
            "fetched": "2027-01-05T00:00:00+00:00",
        }
    manifest = tmp_path / "track_t_data.json"
    manifest.write_text(json.dumps({"files": listing}), encoding="utf-8")
    monkeypatch.setattr(core, "DATA_MANIFEST", manifest)
    return data


@pytest.fixture(scope="module")
def payloads() -> dict[str, bytes]:
    return {
        markets.FX_FILE: synthetic.fx_zip(),
        markets.RATES_FILE: synthetic.oecd_rates(),
        markets.CPI_FILE: synthetic.oecd_cpi(),
        markets.PINK_FILE: synthetic.pink_zip(),
        accounts.MRTS_FILE: synthetic.mrts_xlsx(),
        macro.UNEMPLOYMENT_FILE: synthetic.unemployment(),
        "frb_h15_release.zip": synthetic.h15_zip(),
        **synthetic.imf_files(),
    }


@pytest.fixture
def data(tmp_path: Path, payloads: dict[str, bytes], monkeypatch: pytest.MonkeyPatch) -> Path:
    return _write(tmp_path, payloads, monkeypatch)


# ---------------------------------------------------------------- shared helpers


def test_cross_section_same_period_and_flags() -> None:
    a = (np.array(["2000-01", "2000-02"], dtype="datetime64[M]"), np.array([1.0, np.nan]))
    b = (np.array(["2000-02", "2000-03"], dtype="datetime64[M]"), np.array([3.0, 5.0]))
    periods, means = theory.cross_section({"a": a, "b": b})
    assert periods.astype(str).tolist() == ["2000-01", "2000-02", "2000-03"]
    assert means.tolist() == [1.0, 3.0, 5.0]
    c = (b[0], np.array([10.0, 5.0]))
    _, medians = theory.cross_section({"a": a, "b": b, "c": c}, "median")
    assert medians.tolist() == [1.0, 6.5, 5.0]
    wanted = np.array(["1999-12", "2000-02"], dtype="datetime64[M]")
    assert np.isnan(theory.same_period(b, wanted)[0]) and theory.same_period(b, wanted)[1] == 3.0
    value, known = theory.with_flag(np.array([np.nan, 2.0]))
    assert value.tolist() == [0.0, 2.0] and known.tolist() == [0.0, 1.0]


def test_zip_members_are_checked() -> None:
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("a.csv", b"x")
    assert core.zip_member(archive.getvalue(), "a.csv") == b"x"
    with pytest.raises(core.DataError, match="not in the archive"):
        core.zip_member(archive.getvalue(), "b.csv")


def test_zip_member_size_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("a.csv", b"x" * 10)
    monkeypatch.setattr(core, "MAX_MEMBER_BYTES", 5)
    with pytest.raises(core.DataError, match="larger than"):
        core.zip_member(archive.getvalue(), "a.csv")


# ---------------------------------------------------------------- FX


def test_fx_reader_and_monthly_aggregates(data: Path) -> None:
    daily = markets.read_fx(
        core.zip_member(core.checked_bytes(markets.FX_FILE, data), "Foreign_Exchange_Rates.csv")
    )
    assert set(daily) == {code for code, _ in markets.FX_CURRENCIES.values()}
    days, values = daily["EUR"]
    assert np.isnan(values).sum() > 0  # the 'ND' days
    months = markets.fx_months(days, values)
    periods, level = months["level"]
    assert periods[0] == np.datetime64("2000-01", "M") and np.isfinite(level).all()
    assert np.isfinite(months["log_rv"][1][1:-1]).all()
    assert np.isnan(months["log_rv"][1][-1])  # the last month has fewer than 15 returns
    flat = markets.fx_months(*daily["HKD"])
    assert np.isneginf(flat["log_rv"][1][1:-1]).all()  # a peg has no variance
    assert np.isfinite(flat["log_rv_day"][1][1:]).all()  # the floor keeps the day term finite
    empty = markets.fx_months(days[:1], values[:1])
    assert all(len(p) == 0 for p, _ in empty.values())
    few = markets.fx_months(days[:10], values[:10])
    assert np.isnan(few["log_rv"][1]).all()


def test_fx_reader_refuses_a_bad_file() -> None:
    with pytest.raises(core.DataError, match="no date column"):
        markets.read_fx(b"a,b\n1,2\n")
    with pytest.raises(core.DataError, match="lacks"):
        markets.read_fx(b",Time Serie,JAPAN - YEN/US$\n0,2000-01-03,100\n")
    names = ",".join(f"{p} - X/US$" for p in markets.FX_CURRENCIES)
    ones = ",".join("1" for _ in markets.FX_CURRENCIES)
    backwards = f",Time Serie,{names}\n0,2000-01-04,{ones}\n1,2000-01-03,{ones}\n"
    with pytest.raises(core.DataError, match="not increasing"):
        markets.read_fx(backwards.encode())


@pytest.mark.parametrize("panel_id", ["T04", "T05", "T06", "T14", "T19", "T01"])
def test_group_two_panels_build_without_lookahead(
    panel_id: str, data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if panel_id == "T01":
        from tests.unit.test_track_t_panels import _bls

        bls = _bls({"WPU00000000": 1960, "WPU01": 1960, "WPU05": 1970, "WPU10": 1960})
        (data / macro.PPI_FILE).write_bytes(bls)
        listing = json.loads(core.DATA_MANIFEST.read_text())
        listing["files"][macro.PPI_FILE] = {"sha256": hashlib.sha256(bls).hexdigest()}
        core.DATA_MANIFEST.write_text(json.dumps(listing))
    panel, raw = panels.build(panel_id, data)
    problem = panel.problem
    assert len(problem.train) and len(problem.validation) and len(problem.test)
    assert problem.n_channels == len(panel.channels)
    problems.scaled(problem)
    reduced = core.r_only(panel)
    assert reduced.n_channels < problem.n_channels
    out = panels.check_and_record(panel, raw, tmp_path / "manifests")
    assert out["lookahead_check"]["problems"] == 0
    assert {c["group"] for c in out["channels"]} == {"R", "E"}


def test_fx_panel_rules(data: Path) -> None:
    t04, raw = panels.build("T04", data)
    assert "HKD" not in t04.problem.series_names and "HKD" in t04.excluded
    assert len(t04.problem.series_names) == 21
    names = t04.problem.channel_names
    carry = names.index("carry_known")
    by_series = {n: i for i, n in enumerate(t04.problem.series_names)}
    rows = t04.problem.series == by_series["CAD"]  # synthetic CPI but no rate for Canada
    assert t04.problem.windows[rows, :, carry].max() == 0.0
    assert t04.problem.windows[rows, :, names.index("ppp_known")].max() == 1.0
    rows = t04.problem.series == by_series["GBP"]
    assert t04.problem.windows[rows, -1, carry].min() == 1.0
    assert any(k.startswith("carry for") for k in t04.omitted_inputs)
    assert any(k.startswith("PPP gap for") for k in t04.omitted_inputs)
    assert "zero" in t04.problem.basic
    t05, _ = panels.build("T05", data)
    assert t05.problem.target_channel == 0 and "zero" not in t05.problem.basic
    assert all(k.startswith("carry") for k in t05.omitted_inputs)


def test_fx_carry_uses_the_rate_differential(data: Path) -> None:
    raw = markets.raw_fx(data)
    periods = np.array(["2005-06"], dtype="datetime64[M]")
    expected = (
        theory.same_period(raw["rate"]["GBR"], periods)
        - theory.same_period(raw["rate"]["USA"], periods)
    ) / 12.0
    assert np.allclose(markets._carry(raw, "GBR", periods), expected)
    assert np.isnan(markets._carry(raw, "BRA", periods)).all()


# ---------------------------------------------------------------- T06 and T01


def test_pink_sheet_keeps_full_histories(data: Path) -> None:
    pink = markets.pink_prices(data)
    assert set(pink) == set(synthetic.PINK_FULL)  # 'late' starts later, 'broken' has a zero
    moves = markets.commodity_group_moves(pink)
    assert set(moves) == {"food", "energy", "metals"}
    periods, energy = moves["energy"]
    crude, gas = pink["crude"], pink["gas"]
    first = 100.0 * np.mean([np.log(crude[2][1] / crude[2][0]), np.log(gas[2][1] / gas[2][0])])
    assert periods[0] == crude[1][1] and np.isclose(energy[0], first)
    t06, _ = panels.build("T06", data)
    assert set(t06.problem.series_names) == set(synthetic.PINK_FULL)
    assert "seasonal_naive" in t06.problem.basic


def test_pink_sheet_refuses_bad_files() -> None:
    with pytest.raises(core.DataError, match="empty"):
        markets.read_pink(b"month,commodity_id,group,price\n")
    twice = b"month,commodity_id,group,price\n2000-01-01,a,g,1\n2000-01-01,a,g,2\n"
    with pytest.raises(core.DataError, match="a:"):
        markets.read_pink(twice)
    blank = b"month,commodity_id,group,price\n2000-01-01,a,g,\n2000-02-01,a,g,1\n"
    assert markets.read_pink(blank) == {}


def test_t01_reads_last_months_commodity_prices(data: Path) -> None:
    pink = markets.pink_prices(data)
    raw = {
        "ppi": {
            "X": (
                np.datetime64("1984-01", "M") + np.arange(60),
                np.exp(np.cumsum(np.full(60, 0.01))),
            )
        },
        "commodity": markets.commodity_group_moves(pink),
    }
    (series,) = macro.series_t01(raw)
    names = [c.name for c in macro.T01_CHANNELS]
    energy = series.channels[:, names.index("commodity_energy")]
    known = series.channels[:, names.index("commodity_known")]
    periods, moves = raw["commodity"]["energy"]
    at = int(np.flatnonzero(series.periods == periods[0] + np.timedelta64(1, "M"))[0])
    assert known[at] == 1.0 and np.isclose(energy[at], moves[0])  # month t uses month t-1
    assert known[at - 1] == 0.0 and energy[at - 1] == 0.0
    without = macro.series_t01({"ppi": raw["ppi"], "commodity": {}})
    assert without[0].channels[:, names.index("commodity_known")].max() == 0.0


# ---------------------------------------------------------------- T14


def test_census_workbook_reader(data: Path) -> None:
    mrts = accounts.read_mrts(core.checked_bytes(accounts.MRTS_FILE, data))
    assert set(mrts["sales"]) == {f"naics_{k}" for k in accounts.MAJOR_KINDS}
    periods, values = mrts["sales"]["naics_448"]
    assert periods[0] == np.datetime64("1995-01", "M") and len(periods) == 18 * 12
    assert np.isnan(values).sum() == 1  # the suppressed cell
    assert len(mrts["total"]["total"][0]) == 18 * 12
    sheets = accounts.read_xlsx(core.checked_bytes(accounts.MRTS_FILE, data))
    assert set(sheets) == {str(y) for y in range(1995, 2013)}
    t14, _ = panels.build("T14", data)
    assert len(t14.problem.series_names) == 13
    assert "seasonal_naive" in t14.problem.basic and t14.problem.target_channel == 0


def _xlsx(sheet_body: str, shared: str = "<sst/>", extra: dict[str, bytes] | None = None) -> bytes:
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    members = {
        "xl/workbook.xml": (
            f'<workbook xmlns="{ns}" xmlns:r="{rel}"><sheets>'
            '<sheet name="2000" sheetId="1" r:id="rId1"/></sheets></workbook>'
        ).encode(),
        "xl/_rels/workbook.xml.rels": (
            b'<Relationships><Relationship Id="rId1" Target="/xl/worksheets/s.xml"/>'
            b"</Relationships>"
        ),
        "xl/worksheets/s.xml": (
            f'<worksheet xmlns="{ns}"><sheetData>{sheet_body}</sheetData></worksheet>'
        ).encode(),
        **(extra or {}),
    }
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name, payload in members.items():
            z.writestr(name, payload)
    return out.getvalue()


def test_census_reader_refuses_bad_workbooks(monkeypatch: pytest.MonkeyPatch) -> None:
    inline = (
        '<row r="5"><c r="C5" t="inlineStr"><is><t>Jan. 2000</t></is></c>'
        '<c r="D5" t="str"><v>x</v></c></row>'
    )
    sheets = accounts.read_xlsx(_xlsx(inline))
    assert sheets["2000"][0] == {"C": "Jan. 2000", "D": "x"}
    with pytest.raises(core.DataError, match="no row of month labels"):
        accounts.read_mrts(_xlsx(inline))
    months = "".join(
        f'<c r="{c}5" t="inlineStr"><is><t>{m} 2000</t></is></c>'
        for c, m in zip("CDEFGH", ["Jan.", "Feb.", "Mar.", "Apr.", "May", "Jun."], strict=True)
    )
    with pytest.raises(core.DataError, match="no not adjusted block"):
        accounts.read_mrts(_xlsx(f'<row r="5">{months}</row>'))
    block = (
        f'<row r="5">{months}</row>'
        '<row r="6"><c r="B6" t="inlineStr"><is><t>NOT ADJUSTED</t></is></c></row>'
        '<row r="7"><c r="A7"><v>441</v></c><c r="C7"><v>1</v></c></row>'
    )
    with pytest.raises(core.DataError, match="lacks"):
        accounts.read_mrts(_xlsx(block))
    with pytest.raises(core.DataError, match="DTD"):
        accounts.read_xlsx(_xlsx('<!DOCTYPE x [<!ENTITY a "b">]><row/>'))
    monkeypatch.setattr(accounts, "MAX_MEMBER_BYTES", 10)
    with pytest.raises(core.DataError, match="larger than"):
        accounts.read_xlsx(_xlsx(inline))


# ---------------------------------------------------------------- T19


def test_imf_reader_and_euro_conversion(data: Path) -> None:
    bop = accounts.read_imf(core.checked_bytes(accounts.BOP_FILE, data), by_indicator=True)
    assert "AAA|D_F" in bop and "BBB|P_F" in bop
    assert np.isfinite(bop["BBB|P_F"][1]).all()  # the empty value was skipped
    rates = accounts.read_imf(core.checked_bytes(accounts.ER_FILE, data))
    converted = accounts.euro_rates(rates)
    periods, values = converted["DEU"]
    assert periods[0] == np.datetime64("1991-01", "M") and np.allclose(values, 1.0)
    assert np.datetime64("2005-01", "M") in periods  # the euro area's rate after adoption
    assert converted["AUT"][0][0] == np.datetime64("1999-01", "M")  # euro-area rate only
    only_euro = accounts.euro_rates({"G163": rates["G163"]})
    assert only_euro["FRA"][0][0] == np.datetime64("1999-01", "M")
    with pytest.raises(core.DataError, match="AAA"):
        accounts.read_imf(b"COUNTRY,TIME_PERIOD,OBS_VALUE\nAAA,2000-Q1,1\nAAA,2000-Q1,2\n")


def test_capital_flow_panel_rules(data: Path) -> None:
    t19, raw = panels.build("T19", data)
    names = set(t19.problem.series_names)
    assert {"AAA_direct", "AAA_portfolio", "BBB_direct", "DEU_direct"} <= names
    assert "fewer than" in t19.excluded["DDD_direct"]
    assert t19.excluded["G163_direct"] == "an aggregate, not a country"
    assert min(t19.problem.decision_month) >= accounts.FLOW_START
    series = {s.name: s for s in accounts.series_t19(raw)}
    aaa = series["AAA_direct"]
    assert aaa.periods[0] == accounts.FLOW_START
    ratios = accounts._ratios(raw)["AAA"]
    at = int(np.flatnonzero(ratios["periods"] == np.datetime64("2001-04", "M"))[0])
    gdp = raw["gdp"]["AAA"][1][at - 3 : at + 1] / raw["er"]["AAA"][1][at - 3 : at + 1]
    expected = 100.0 * raw["direct"]["AAA"][1][at] / gdp.mean()
    assert np.isclose(ratios["direct"][at], expected)
    assert "seasonal_naive" in t19.problem.basic


def test_registry_lists_every_built_panel() -> None:
    built = {"T01", "T02", "T03", "T04", "T05", "T06", "T07", "T09", "T10", "T11", "T12"}
    built |= {"T13", "T14", "T18", "T19"}
    assert built | {"T08_hike", "T08_cut", "T09_lv"} == set(panels.BUILDERS)
    assert set(panels.BUILDERS) == set(panels.SERIES) == set(panels.TIMINGS)
