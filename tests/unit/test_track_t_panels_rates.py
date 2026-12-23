"""Track T panels T07 (interest rates) and T08 (monetary policy), and T14's policy-rate input, on
synthetic data in the layouts of the Federal Reserve and BLS files (`track_t_synthetic`)."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from prometheus.selection import panels
from prometheus.selection.panels import accounts, core, macro, rates
from tests.unit import track_t_synthetic as synthetic

FETCHED = "2016-02-11T09:00:00+00:00"


@pytest.fixture(scope="module")
def payloads() -> dict[str, bytes]:
    archive, recent = synthetic.target_pages()
    return {
        rates.H15_FILE: synthetic.h15_zip(),
        rates.GSW_FILE: synthetic.gsw_csv(),
        rates.TARGET_FILES[0]: archive,
        rates.TARGET_FILES[1]: recent,
        rates.HISTORY_FILE: synthetic.fomc_history_zip(),
        rates.CALENDAR_FILE: synthetic.fomc_calendar(),
        rates.CPI_FILE: synthetic.bls_cpi(),
        macro.UNEMPLOYMENT_FILE: synthetic.unemployment(),
        accounts.MRTS_FILE: synthetic.mrts_xlsx(),
    }


@pytest.fixture
def data(tmp_path: Path, payloads: dict[str, bytes], monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "data"
    folder.mkdir()
    listing = {}
    for name, payload in payloads.items():
        (folder / name).write_bytes(payload)
        listing[name] = {"sha256": hashlib.sha256(payload).hexdigest(), "fetched": FETCHED}
    manifest = tmp_path / "track_t_data.json"
    manifest.write_text(json.dumps({"files": listing}), encoding="utf-8")
    monkeypatch.setattr(core, "DATA_MANIFEST", manifest)
    return folder


# ---------------------------------------------------------------- readers


def test_h15_reads_month_ends_and_means_and_skips_unavailable_days() -> None:
    xml = (
        '<m:M xmlns:m="urn:m" xmlns:k="urn:k"><k:Series SERIES_NAME="A">'
        '<k:Obs TIME_PERIOD="2000-01-03" OBS_VALUE="1.0" OBS_STATUS="A"/>'
        '<k:Obs TIME_PERIOD="2000-01-31" OBS_VALUE="3.0" OBS_STATUS="A"/>'
        '<k:Obs TIME_PERIOD="2000-02-01" OBS_VALUE="-9999" OBS_STATUS="ND"/>'
        '<k:Obs TIME_PERIOD="2000-02-02" OBS_VALUE="5.0" OBS_STATUS="A"/>'
        '</k:Series><k:Series SERIES_NAME="B">'
        '<k:Obs TIME_PERIOD="2000-01-03" OBS_VALUE="9.0" OBS_STATUS="A"/></k:Series></m:M>'
    )
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("H15_data.xml", xml)
    found = rates.read_h15(out.getvalue(), {"A": "last"})
    assert found["A"][0].astype(str).tolist() == ["2000-01", "2000-02"]
    assert found["A"][1].tolist() == [3.0, 5.0]
    assert rates.read_h15(out.getvalue(), {"A": "mean"})["A"][1].tolist() == [2.0, 5.0]
    with pytest.raises(core.DataError, match="lacks"):
        rates.read_h15(out.getvalue(), {"C": "last"})
    hostile = io.BytesIO()
    with zipfile.ZipFile(hostile, "w") as z:
        z.writestr("H15_data.xml", '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY e "y">]><x/>')
    with pytest.raises(core.DataError, match="document type"):
        rates.read_h15(hostile.getvalue(), {"A": "last"})


def test_gsw_skips_notes_and_missing_values() -> None:
    found = rates.read_gsw(synthetic.gsw_csv(months=72))
    assert len(found["BETA0"][0]) == 72
    assert len(found["SVENY20"][0]) == 12  # 'NA' before 1990
    with pytest.raises(core.DataError, match="header"):
        rates.read_gsw(b"no header here\n1,2\n")


def test_target_changes_handle_ranges_wide_cuts_and_both_pages() -> None:
    archive, recent = synthetic.target_pages()
    changes = rates.read_target_changes([archive, recent])
    days = [d for d, _, _ in changes]
    assert days == sorted(days) and len(set(days)) == len(days)
    assert all(points in (-100, -25, 25) for _, points, _ in changes)
    december = [c for c in changes if str(c[0]).startswith("2008-12")]
    assert december and december[0][1] == -100  # '75-100' keeps its larger end
    later = [level for d, _, level in changes if d >= np.datetime64("2009-01-01")]
    assert later and min(later) >= 0.25  # the upper end of each range


def test_target_changes_refuse_conflicts_unknown_months_and_empty_pages() -> None:
    def page(rows: str) -> bytes:
        return f"<h4>2001</h4><table><tr>{rows}</tr></table>".encode()

    one = page("<td>May 3</td><td>25</td><td>...</td><td>4.50</td>")
    two = page("<td>May 3</td><td>...</td><td>25</td><td>4.00</td>")
    with pytest.raises(core.DataError, match="two different"):
        rates.read_target_changes([one, two])
    with pytest.raises(core.DataError, match="unknown month"):
        rates.read_target_changes([page("<td>Smarch 3</td><td>25</td><td>0</td><td>4.50</td>")])
    with pytest.raises(core.DataError, match="no target change"):
        rates.read_target_changes([b"<html></html>"])


def test_meetings_keep_scheduled_decision_days_only() -> None:
    days = rates.read_meetings(
        synthetic.fomc_history_zip(1990, 1990), synthetic.fomc_calendar([2015])
    )
    text = [str(d) for d in days]
    assert "1990-02-01" in text and "2015-02-01" in text  # decided on the last day
    assert not {"1990-03-02", "1990-04-04", "2015-08-24"} & set(text)  # unscheduled, call, vote
    assert len(text) == 8 + 8
    with pytest.raises(core.DataError, match="no FOMC meeting"):
        rates.read_meetings(synthetic.fomc_history_zip(1990, 1989), b"<html></html>")


def test_download_cut_and_trailing_mean(tmp_path: Path) -> None:
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps({"files": {"a": {"fetched": FETCHED}, "b": {}}}))
    assert str(rates.last_whole_month("a", manifest)) == "2016-01"
    with pytest.raises(core.DataError, match="download time"):
        rates.last_whole_month("b", manifest)
    x = np.array([1.0, np.nan, 3.0, 5.0])
    out = rates.trailing_mean(x, 3, 2)
    assert np.isnan(out[:2]).all() and out[2] == 2.0 and out[3] == 4.0
    assert np.isnan(rates.trailing_mean(np.array([np.nan, np.nan, 1.0]), 3, 2)[2])


# ---------------------------------------------------------------- panels


def test_t07_builds_without_look_ahead(data: Path) -> None:
    panel, raw = panels.build("T07", data)
    entry = panels.check_and_record(panel, raw, write=False)
    assert entry["lookahead_check"]["problems"] == 0
    names = [c["name"] for c in entry["channels"]]
    assert names[:2] == ["change", "level"] and "taylor_gap" in names
    assert "1m" in entry["excluded"]  # starts too late for three training years
    assert panel.problem.kind == "regression" and panel.problem.target_channel == 0
    assert entry["split"]["test"][1] <= "2016-01"  # cut at the last whole month
    assert "30y" in entry["missing_target_periods"]  # months Treasury did not compute
    p30, v30 = raw["cmt"]["30y"]
    assert not np.any((p30 >= np.datetime64("2002-02")) & (p30 <= np.datetime64("2006-01")))
    known = panel.problem.windows[:, -1, names.index("taylor_known")]
    assert set(np.unique(known)) <= {0.0, 1.0} and known.max() == 1.0


def test_t08_is_two_binary_panels_on_the_same_months(data: Path) -> None:
    hike, raw = panels.build("T08_hike", data)
    cut, _ = panels.build("T08_cut", data)
    for panel in (hike, cut):
        entry = panels.check_and_record(panel, raw, write=False)
        assert entry["kind"] == "classification"
        assert 0 <= int(entry["training_positives"]) <= entry["samples"]["train"]  # type: ignore[call-overload,operator]
        problem = panel.problem
        assert problem.target_channel is None and problem.values == {}
        assert set(np.unique(problem.target)) <= {0.0, 1.0}
        assert {"persistence", "expanding_mean", "zero"} <= set(problem.basic)
    assert np.array_equal(hike.problem.target_month, cut.problem.target_month)
    assert not np.any((hike.problem.target == 1) & (cut.problem.target == 1))
    names = [c.name for c in hike.channels]
    nxt = hike.problem.windows[:, -1, names.index("meeting_next")]
    assert 0 < nxt.mean() < 1
    assert core.r_only(hike).target_channel is None


def test_assemble_guards_classification_targets() -> None:
    periods = np.arange(np.datetime64("2000-01"), np.datetime64("2010-01"))
    channels = (core.Channel("x", "R", "x"),)
    values = np.arange(len(periods), dtype=float) % 2
    series = core.Series("s", periods, values[:, None], values)
    common = {
        "panel_id": "X",
        "name": "x",
        "title": "x",
        "frequency": "M",
        "channels": channels,
        "sources": (),
        "kind": "classification",
    }
    with pytest.raises(core.DataError, match="no target channel"):
        core.assemble(series=[series], target_channel=0, **common)  # type: ignore[arg-type]
    bad = core.Series("s", periods, values[:, None], values * 2)
    with pytest.raises(core.DataError, match="other than 0 and 1"):
        core.assemble(series=[bad], target_channel=None, **common)  # type: ignore[arg-type]


def test_t14_gets_the_policy_rate_change(data: Path) -> None:
    panel, raw = panels.build("T14", data)
    entry = panels.check_and_record(panel, raw, write=False)
    names = [c["name"] for c in entry["channels"]]
    assert names[-2:] == ["policy_rate_change", "policy_known"]
    assert "frb_h15_release.zip" in entry["sources"]
    assert not entry["omitted_inputs"]
