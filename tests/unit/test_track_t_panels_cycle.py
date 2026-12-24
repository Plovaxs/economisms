"""Track T panels T13 (bank failures) and T18 (recessions), the delayed-label basic rules and the
one-sided Markov-switching input, on synthetic data (`track_t_synthetic`)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from prometheus.selection import panels
from prometheus.selection.panels import core, cycle, macro, rates
from tests.unit import track_t_synthetic as synthetic

FETCHED = "2016-02-11T09:00:00+00:00"


@pytest.fixture(scope="module")
def payloads() -> dict[str, bytes]:
    return {
        rates.H15_FILE: synthetic.h15_zip(),
        cycle.FDIC_FILE: synthetic.fdic_failures(),
        macro.UNEMPLOYMENT_FILE: synthetic.unemployment(),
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


def test_failures_are_counted_per_quarter_with_zeros() -> None:
    payload = json.dumps(
        {
            "data": [
                {"data": {"FAILDATE": "2/3/2000", "RESTYPE": "FAILURE"}},
                {"data": {"FAILDATE": "3/30/2000", "RESTYPE": "FAILURE"}},
                {"data": {"FAILDATE": "12/1/2000", "RESTYPE": "ASSISTANCE"}},
            ]
        }
    ).encode()
    found = cycle.read_failures(payload)
    assert found["failures"][0].astype(str).tolist() == ["2000-01", "2000-04", "2000-07", "2000-10"]
    assert found["failures"][1].tolist() == [2.0, 0.0, 0.0, 0.0]
    assert found["assistance"][1].tolist() == [0.0, 0.0, 0.0, 1.0]
    odd = json.dumps({"data": [{"data": {"FAILDATE": "1/1/2000", "RESTYPE": "MERGER"}}]})
    with pytest.raises(core.DataError, match="unknown FDIC"):
        cycle.read_failures(odd.encode())
    with pytest.raises(core.DataError, match="no transaction"):
        cycle.read_failures(b'{"data": []}')


def test_t13_builds_without_look_ahead(data: Path) -> None:
    panel, raw = panels.build("T13", data)
    entry = panels.check_and_record(panel, raw, write=False)
    assert entry["lookahead_check"]["problems"] == 0
    assert entry["frequency"] == "Q" and entry["split"]["test"][1] <= "2015-10"
    assert set(entry["basic_rules"]) == {"persistence", "expanding_mean", "mean_4"}
    assert "credit growth" in entry["omitted_inputs"]
    assert raw["fdic"]["failures"][0][-1] == np.datetime64("2015-10")  # last whole quarter
    assert np.all(panel.problem.target >= 0)


def test_last_whole_quarter_when_the_download_month_ends_a_quarter(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    listing = json.loads(core.DATA_MANIFEST.read_text())
    listing["files"][cycle.FDIC_FILE]["fetched"] = "2016-01-05T00:00:00+00:00"  # cut: 2015-12
    manifest = tmp_path / "other.json"
    manifest.write_text(json.dumps(listing))
    monkeypatch.setattr(core, "DATA_MANIFEST", manifest)
    assert cycle.raw_t13(data)["fdic"]["failures"][0][-1] == np.datetime64("2015-10")


def test_quiet_quarters_after_the_last_failure_count_as_zero(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = [
        {"data": {"FAILDATE": "5/2/2014", "RESTYPE": "FAILURE"}},
        {"data": {"FAILDATE": "1/20/2016", "RESTYPE": "FAILURE"}},  # unfinished quarter
    ]
    payload = json.dumps({"data": rows}).encode()
    (data / cycle.FDIC_FILE).write_bytes(payload)
    listing = json.loads(core.DATA_MANIFEST.read_text())
    listing["files"][cycle.FDIC_FILE]["sha256"] = hashlib.sha256(payload).hexdigest()
    manifest = tmp_path / "quiet.json"
    manifest.write_text(json.dumps(listing))
    monkeypatch.setattr(core, "DATA_MANIFEST", manifest)
    quarters, counts = cycle.raw_t13(data)["fdic"]["failures"]
    assert quarters.astype(str).tolist() == [
        "2014-04",
        "2014-07",
        "2014-10",
        "2015-01",
        "2015-04",
        "2015-07",
        "2015-10",
    ]
    assert counts.tolist() == [1.0, 0, 0, 0, 0, 0, 0]


def test_t18_reads_no_label_and_delays_the_basic_rules(data: Path) -> None:
    panel, raw = panels.build("T18", data)
    entry = panels.check_and_record(panel, raw, write=False)
    assert entry["kind"] == "classification" and entry["lookahead_check"]["problems"] == 0
    problem = panel.problem
    months, labels = raw["label"]["nber"]
    assert str(months[0]) == "1962-01" and str(months[-1]) == "2015-01"  # settled labels only
    lookup = dict(zip(months.astype(str).tolist(), labels.tolist(), strict=True))
    for i in range(0, len(problem.target), 97):
        decision = problem.decision_month[i]
        earlier = str(decision - np.timedelta64(cycle.LABEL_LAG, "M"))
        assert problem.basic["persistence"][i] == lookup[earlier]
    names = [c.name for c in panel.channels]
    assert not any("label" in n or "recession" in n for n in names)
    known = problem.windows[:, -1, names.index("ms_known")]
    assert known.max() == 1.0 and known.min() == 0.0
    stress = problem.windows[:, -1, names.index("ms_stress")]
    assert np.all((stress >= 0) & (stress <= 1))


def test_markov_switching_input_is_one_sided() -> None:
    rng = np.random.default_rng(3)
    periods = np.arange(np.datetime64("1980-01"), np.datetime64("2000-01"))
    calm = rng.normal(0, 0.1, len(periods))
    calm[100:115] += rng.normal(0.3, 0.4, 15)
    calm[5] = np.nan
    full = cycle.ms_stress(calm, periods)
    assert np.isnan(full[: cycle.MS_MINIMUM]).all() and np.isfinite(full[-24:]).all()
    cut = 200
    short = cycle.ms_stress(calm[:cut], periods[:cut])
    same = np.isclose(full[:cut], short) | (np.isnan(full[:cut]) & np.isnan(short))
    assert same.all()
    assert np.isnan(cycle.ms_stress(np.full(150, np.nan), periods[:150])).all()


def test_basic_rules_can_read_a_delayed_label() -> None:
    periods = np.arange(np.datetime64("2000-01"), np.datetime64("2012-01"))
    target = (np.arange(len(periods)) // 7 % 2).astype(float)
    series = core.Series("s", periods, np.ones((len(periods), 1)), target)
    panel = core.assemble(
        panel_id="X",
        name="x",
        title="x",
        frequency="M",
        series=[series],
        channels=(core.Channel("one", "E", "constant", False),),
        target_channel=None,
        kind="classification",
        label_lag=5,
        sources=(),
    )
    problem = panel.problem
    position = np.searchsorted(periods, problem.decision_month)
    assert np.array_equal(problem.basic["persistence"], target[position - 5])
