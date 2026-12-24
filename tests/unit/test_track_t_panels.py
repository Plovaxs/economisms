"""Track T panel building (PROTOCOL_PANELS.md sections 2, 4 and 8) on synthetic data.

The real raw files are not in the repository; every test here writes its own small files into
pytest's temporary directories, with a download manifest that matches them.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from prometheus.arena.v2 import problems, sources
from prometheus.selection import __main__ as entry
from prometheus.selection import panels
from prometheus.selection.panels import core, macro, markets, theory
from prometheus.selection.panels.core import Channel, Raw, Series, Timing
from tests.unit import track_t_synthetic

RNG = np.random.default_rng(0)


def _months(first: str, n: int, step: int = 1) -> np.ndarray:
    return np.datetime64(first, "M") + np.arange(n) * step


# ---------------------------------------------------------------- theory


@pytest.mark.parametrize(
    "op",
    [
        lambda x: theory.lag(x, 2),
        lambda x: theory.change(x, 3),
        lambda x: theory.rolling_mean(x, 4),
        lambda x: theory.gap_to_mean(x, 5),
        lambda x: theory.hp_gap(x, 1600.0),
        theory.sahm,
    ],
)
def test_every_theory_input_uses_only_the_past(op: object) -> None:
    x = np.cumsum(RNG.normal(size=120))
    x[[40, 41, 90]] = np.nan
    full = op(x)  # type: ignore[operator]
    for k in (3, 15, 42, 60, 91, 119):
        np.testing.assert_array_equal(op(x[:k]), full[:k])  # type: ignore[operator]


def test_theory_inputs_on_known_cases() -> None:
    line = np.arange(50, dtype=float)
    assert np.allclose(theory.hp_gap(line, 1600.0)[10:], 0.0, atol=1e-3)
    assert np.isnan(theory.hp_gap(line[:2], 1600.0)).all()
    assert np.isnan(theory.hp_gap(np.array([1.0, np.nan, 2.0, np.nan]), 1.0)).all()
    assert np.allclose(theory.sahm(np.full(30, 5.0))[14:], 0.0)
    rising = np.concatenate([np.full(20, 4.0), np.full(10, 5.0)])
    assert theory.sahm(rising)[-1] == pytest.approx(1.0)
    with_gap = np.array([1.0, 2.0, np.nan, 4.0, 5.0, 6.0])
    assert np.isnan(theory.rolling_mean(with_gap, 2)[[2, 3]]).all()
    assert theory.rolling_mean(with_gap, 2)[5] == 5.5
    assert np.isnan(theory.rolling_mean(with_gap, 10)).all()
    assert np.isnan(theory.lag(with_gap, 10)).all()
    sin, cos = theory.calendar(_months("2000-01", 12), "M")
    assert sin[0] == 0.0 and cos[0] == 1.0 and sin[3] == pytest.approx(1.0)
    sin, _ = theory.calendar(_months("2000-01", 4, 3), "Q")
    assert sin[1] == pytest.approx(1.0)


def test_a_source_is_used_only_once_published() -> None:
    quarters = _months("2000-01", 4, 3)
    months = _months("2000-01", 15)
    value, known = theory.available_at(
        quarters, np.array([1.0, 2.0, 3.0, 4.0]), Timing("Q", 3), months
    )
    # Q1 2000 ends in March and comes out three months later, in June
    assert known[:5].sum() == 0 and known[5] == 1 and value[5] == 1.0
    assert value[8] == 2.0 and value[14] == 4.0
    value, known = theory.available_at(quarters, np.full(4, np.nan), Timing("Q"), months)
    assert not known.any() and not value.any()
    # a quarterly panel sees a monthly source up to the end of its quarter
    value, _ = theory.available_at(months, np.arange(15.0), Timing("M"), quarters, panel_step=3)
    assert value.tolist() == [2.0, 5.0, 8.0, 11.0]


# ---------------------------------------------------------------- core


def test_periods_grids_and_codes() -> None:
    assert core.period("2001-Q3") == np.datetime64("2001-07", "M")
    assert core.period("200107") == np.datetime64("2001-07", "M")
    assert core.period("2001") == np.datetime64("2001-01", "M")
    assert core.period(" 2001-07 ") == np.datetime64("2001-07", "M")
    with pytest.raises(core.DataError):
        core.period("2001-Q5")
    periods, values = core.ordered(
        {np.datetime64("2001-02", "M"): 2.0, np.datetime64("2001-01", "M"): 1.0}
    )
    assert values.tolist() == [1.0, 2.0]
    with pytest.raises(core.DataError):
        core.ordered([(np.datetime64("2001-01", "M"), 1.0)] * 2)
    grid, filled = core.on_grid(_months("2001-01", 3)[[0, 2]], np.array([1.0, 3.0]), 1)
    assert len(grid) == 3 and np.isnan(filled[1])
    assert core.inner_gaps(np.array([np.nan, 1.0, np.nan, 2.0, np.nan])) == 1
    assert core.inner_gaps(np.array([np.nan])) == 0
    assert len(core.on_grid(_months("2001-01", 2), np.full(2, np.nan), 1)[0]) == 0
    with pytest.raises(core.DataError):
        core.on_grid(_months("2001-01", 2), np.ones(2), 3)
    assert core.is_country("USA") and not core.is_country("G20")
    assert not core.is_country("OECD") and not core.is_country("EA")


def test_split_rule_and_publication_cut() -> None:
    split = core.split_dates(_months("2000-01", 100), gap=1)
    assert split.train == ("2000-01", "2004-12")  # 60 dates
    assert split.validation == ("2005-02", "2006-08")  # 20 dates less the gap
    assert split.test == ("2006-10", "2008-04")
    assert split.as_dict()["gap_periods"] == 1
    with pytest.raises(core.DataError):
        core.split_dates(_months("2000-01", 3))
    raw: Raw = {"q": {"A": (_months("2000-01", 4, 3), np.arange(4.0))}}
    cut = core.truncate(raw, np.datetime64("2000-07", "M"), {"q": Timing("Q", 2)})
    assert cut["q"]["A"][1].tolist() == [0.0]  # Q1 is out in May; Q2 ends in June, out in August
    cut = core.truncate(raw, np.datetime64("2000-08", "M"), {"q": Timing("Q", 2)})
    assert cut["q"]["A"][1].tolist() == [0.0, 1.0]


def test_basic_rules_skip_missing_values() -> None:
    values = np.array([1.0, 2.0, np.nan, 4.0, 5.0])
    rules = core.basic_rules(values, np.array([1, 4]), 12, seasonal=True, zero=True)
    assert rules["persistence"].tolist() == [2.0, 5.0]
    assert rules["expanding_mean"].tolist() == [1.5, 3.0]
    assert rules["mean_12"].tolist() == [1.5, 3.0]
    assert np.isnan(rules["seasonal_naive"]).all() and not rules["zero"].any()
    gap = core.basic_rules(
        np.array([np.nan, np.nan, 1.0]), np.array([1]), 1, seasonal=False, zero=False
    )
    assert np.isnan(gap["mean_3"][0])


CHANNELS = (Channel("own", "R", "own past"), Channel("theory", "E", "a theory input"))


def _series(name: str, first: str, n: int, gap_at: int | None = None) -> Series:
    periods = _months(first, n)
    target = RNG.normal(size=n)
    if gap_at is not None:
        target[gap_at] = np.nan
    return Series(name, periods, np.column_stack([target, theory.rolling_mean(target, 3)]), target)


def test_assemble_splits_by_date_and_leaves_out_what_cannot_be_trained() -> None:
    panel = core.assemble(
        panel_id="TX",
        name="tx",
        title="synthetic",
        frequency="M",
        series=[
            _series("AAA", "1980-01", 400, gap_at=200),
            _series("BBB", "1985-01", 300),
            _series("LATE", "2010-01", 100),
            _series("TINY", "2000-01", 10),
        ],
        channels=CHANNELS,
        target_channel=0,
        sources=("x.csv",),
        seasonal=True,
        zero=True,
        excluded={"EA": "an aggregate"},
    )
    problem = panel.problem
    assert problem.series_names == ("AAA", "BBB")
    assert panel.excluded["TINY"] == "no complete window"
    assert "training targets" in panel.excluded["LATE"] and panel.excluded["EA"] == "an aggregate"
    assert set(problem.basic) == {
        "persistence",
        "expanding_mean",
        "mean_12",
        "seasonal_naive",
        "zero",
    }
    # no window or target touches AAA's missing month
    own = problem.series == 0
    touching = (problem.decision_month[own] >= np.datetime64("1996-09", "M")) & (
        problem.decision_month[own] <= np.datetime64("1999-07", "M")
    )
    assert not touching.any()
    assert (
        problem.target_month[problem.train].max() < problem.target_month[problem.validation].min()
    )
    problems.scaled(problem)  # every series trains
    reduced = core.r_only(panel)
    assert (
        reduced.channel_names == ("own",) and reduced.windows.shape[:2] == problem.windows.shape[:2]
    )
    assert reduced.target_channel == 0
    entry_ = core.manifest(panel, ["1990-01"], {"x.csv": "0" * 64})
    assert entry_["missing_target_periods"] == {"AAA": 1}
    assert entry_["fingerprint_sha256"] == core.fingerprint(problem)
    assert (
        core.fingerprint(
            core.assemble(
                panel_id="TX",
                name="tx",
                title="synthetic",
                frequency="M",
                series=[_series("C", "1980-01", 300)],
                channels=CHANNELS,
                target_channel=0,
                sources=(),
            ).problem
        )
        != entry_["fingerprint_sha256"]
    )


def test_assemble_rejects_bad_series() -> None:
    def make(series: Sequence[Series]) -> None:
        core.assemble(
            panel_id="TX",
            name="tx",
            title="t",
            frequency="M",
            series=series,
            channels=CHANNELS,
            target_channel=0,
            sources=(),
        )

    with pytest.raises(core.DataError, match="no series left"):
        make([])
    bad = _series("A", "1980-01", 100)
    with pytest.raises(core.DataError, match="channels"):
        make([Series("A", bad.periods, bad.channels[:, :1], bad.target)])
    with pytest.raises(core.DataError, match="consecutive"):
        make([Series("A", _months("1980-01", 100, 2), bad.channels, bad.target)])
    nothing = Series("A", bad.periods, bad.channels, np.full(100, np.nan))
    with pytest.raises(core.DataError, match="no series left"):
        make([nothing])


def _honest(raw: Raw) -> list[Series]:
    periods, values = raw["s"]["A"]
    return [Series("A", periods, np.column_stack([values, theory.rolling_mean(values, 3)]), values)]


def _leaky(raw: Raw) -> list[Series]:
    periods, values = raw["s"]["A"]
    ahead = np.append(values[1:], np.nan)
    return [Series("A", periods, np.column_stack([values, ahead]), values)]


def _shifted(raw: Raw) -> list[Series]:
    periods, values = raw["s"]["A"]
    return [
        Series("A", periods - np.timedelta64(int(len(values) < 50), "M"), values[:, None], values)
    ]


def test_lookahead_check_catches_a_leak() -> None:
    raw: Raw = {"s": {"A": (_months("2000-01", 60), RNG.normal(size=60))}}
    timing = {"s": Timing("M")}
    cuts = [np.datetime64("2002-06", "M")]
    assert core.lookahead(_honest, raw, cuts, "M", timing) == []
    found = core.lookahead(_leaky, raw, cuts, "M", timing)
    assert found and "channels [1]" in found[0]
    assert "periods differ" in core.lookahead(_shifted, raw, cuts, "M", timing)[0]
    assert (
        core.lookahead(
            lambda r: [] if len(r["s"]["A"][0]) < 60 else _honest(r), raw, cuts, "M", timing
        )
        == []
    )


def _write_data(tmp_path: Path, files: dict[str, bytes], monkeypatch: pytest.MonkeyPatch) -> Path:
    data = tmp_path / "data"
    data.mkdir()
    listing = {}
    for name, payload in files.items():
        (data / name).write_bytes(payload)
        listing[name] = {"sha256": hashlib.sha256(payload).hexdigest()}
    manifest = tmp_path / "track_t_data.json"
    manifest.write_text(json.dumps({"files": listing}), encoding="utf-8")
    monkeypatch.setattr(core, "DATA_MANIFEST", manifest)
    return data


def test_raw_files_are_checked_against_the_download_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _write_data(tmp_path, {"a.csv": b"x"}, monkeypatch)
    assert core.checked_bytes("a.csv", data) == b"x"
    assert core.source_digests(["a.csv"]) == {"a.csv": hashlib.sha256(b"x").hexdigest()}
    with pytest.raises(core.DataError, match="not in"):
        core.checked_bytes("b.csv", data)
    (data / "a.csv").write_bytes(b"y")
    with pytest.raises(core.DataError, match="does not match"):
        core.checked_bytes("a.csv", data)


# ---------------------------------------------------------------- synthetic raw files


def _bls(series: dict[str, int], years: int = 30) -> bytes:
    responses = []
    for sid, start in series.items():
        data = []
        level = 100.0
        for year in range(start, start + years):
            for month in range(1, 14):
                level *= float(np.exp(RNG.normal(0.002, 0.01)))
                data.append(
                    {
                        "year": str(year),
                        "period": f"M{month:02d}",
                        "value": "-" if (year, month) == (start + 5, 3) else f"{level:.3f}",
                    }
                )
        responses.append(
            {
                "status": "REQUEST_SUCCEEDED",
                "message": [],
                "Results": {"series": [{"seriesID": sid, "data": data}]},
            }
        )
    responses.append(
        {
            "status": "REQUEST_SUCCEEDED",
            "message": [],
            "Results": {"series": [{"seriesID": "WPU04", "data": []}]},
        }
    )
    return json.dumps(responses).encode()


def _oecd(rows: list[dict[str, str]]) -> bytes:
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=sorted({k for r in rows for k in r}))
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def _unemployment(areas: dict[str, int]) -> bytes:
    rows = []
    for area, years in areas.items():
        rate = 6.0
        for i, month in enumerate(_months("1975-01", 12 * years)):
            rate = max(1.0, rate + RNG.normal(0, 0.1))
            for adjustment in ("Y", "N"):
                rows.append(
                    {
                        "REF_AREA": area,
                        "ADJUSTMENT": adjustment,
                        "TIME_PERIOD": str(month),
                        "OBS_VALUE": "" if (area, i) == ("AAA", 300) else f"{rate:.2f}",
                    }
                )
    return _oecd(rows)


def _gdp(areas: dict[str, int]) -> bytes:
    rows = []
    for area, years in areas.items():
        for quarter in range(4 * years):
            label = f"{1970 + quarter // 4}-Q{quarter % 4 + 1}"
            base = {
                "REF_AREA": area,
                "FREQ": "Q",
                "TRANSACTION": "B1GQ",
                "SECTOR": "S1",
                "TIME_PERIOD": label,
            }
            rows.append(
                {**base, "TRANSFORMATION": "G1", "OBS_VALUE": f"{RNG.normal(0.6, 0.8):.2f}"}
            )
            rows.append({**base, "TRANSFORMATION": "GY", "OBS_VALUE": "2.0"})
    return _oecd(rows)


def _liquidity(n: int = 300) -> bytes:
    lines = ["% LIQUIDITY FACTORS", "% Month\tAgg Liq."]
    for i, month in enumerate(_months("1962-08", n)):
        level = -99.0 if i == 0 else RNG.normal(-0.03, 0.05)
        lines.append(f"{str(month).replace('-', '')}\t{level:.5f}\t0.0\t0.0")
    return ("\n".join(lines) + "\n").encode()


def _arena_daily(tmp_path: Path, first: str = "1962-01-01", days: int = 9000) -> Path:
    arena = tmp_path / "arena"
    arena.mkdir()
    header = ["date", *sources.INDUSTRIES, "rf"]
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(header)
    start = np.datetime64(first, "D")
    for d in range(days):
        day = start + np.timedelta64(d, "D")
        if day.astype("datetime64[D]").astype(object).weekday() >= 5:
            continue
        returns = [f"{RNG.normal(0.03, 1.0):.4f}" for _ in sources.INDUSTRIES]
        if d == 3:
            returns[0] = ""
        writer.writerow([str(day), *returns, "" if d == 4 else "0.01"])
    payload = out.getvalue().encode()
    (arena / sources.DAILY_FILE).write_bytes(payload)
    (arena / sources.MANIFEST).write_text(
        json.dumps({sources.DAILY_FILE: hashlib.sha256(payload).hexdigest()}), encoding="utf-8"
    )
    return arena


@pytest.fixture
def raw_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    files = {
        macro.PPI_FILE: _bls(
            {"WPU00000000": 1960, "WPU01": 1960, "WPU03": 1965, "WPU05": 1970, "WPU10": 1960}
        ),
        macro.UNEMPLOYMENT_FILE: _unemployment({"AAA": 45, "BBB": 40, "EA": 40, "CCC": 5}),
        macro.GDP_FILE: _gdp({"AAA": 50, "BBB": 45, "OECD": 50, "DDD": 10}),
        macro.LIQUIDITY_FILE: _liquidity(),
        markets.PINK_FILE: track_t_synthetic.pink_zip(),
    }
    return _write_data(tmp_path, files, monkeypatch)


def test_readers(raw_files: Path) -> None:
    ppi = macro.read_bls(core.checked_bytes(macro.PPI_FILE, raw_files))
    assert "WPU04" not in ppi and len(ppi["WPU01"][0]) == 360  # M13 skipped
    assert np.isnan(ppi["WPU01"][1]).sum() == 1  # the "-" value
    with pytest.raises(core.DataError, match="did not succeed"):
        macro.read_bls(json.dumps([{"status": "REQUEST_NOT_PROCESSED"}]).encode())
    twice = {
        "status": "REQUEST_SUCCEEDED",
        "Results": {
            "series": [
                {"seriesID": "X", "data": [{"year": "2000", "period": "M01", "value": "1"}] * 2}
            ]
        },
    }
    with pytest.raises(core.DataError, match="twice"):
        macro.read_bls(json.dumps([twice]).encode())
    une = macro.read_oecd(
        core.checked_bytes(macro.UNEMPLOYMENT_FILE, raw_files), {"ADJUSTMENT": "Y"}
    )
    assert set(une) == {"AAA", "BBB", "EA", "CCC"} and np.isnan(une["AAA"][1]).sum() == 1
    with pytest.raises(core.DataError, match="AAA"):
        macro.read_oecd(core.checked_bytes(macro.UNEMPLOYMENT_FILE, raw_files), {})
    periods, level = macro.read_pastor_stambaugh(
        core.checked_bytes(macro.LIQUIDITY_FILE, raw_files)
    )
    assert periods[0] == np.datetime64("1962-08", "M") and np.isnan(level[0])
    quarters, means = macro.quarterly_mean(_months("2000-01", 7), np.arange(7.0))
    assert quarters.tolist() == list(_months("2000-01", 2, 3).tolist()) and means.tolist() == [
        1.0,
        4.0,
    ]


@pytest.mark.parametrize("panel_id", ["T01", "T02", "T03"])
def test_panels_build_without_lookahead(panel_id: str, raw_files: Path, tmp_path: Path) -> None:
    panel, raw = panels.build(panel_id, raw_files)
    problem = panel.problem
    assert len(problem.train) and len(problem.validation) and len(problem.test)
    assert problem.n_channels == len(panel.channels)
    problems.scaled(problem)
    reduced = core.r_only(panel)
    assert all(c.group == "R" for c in panel.channels if c.name in reduced.channel_names)
    out = panels.check_and_record(panel, raw, tmp_path / "manifests")
    written = json.loads((tmp_path / "manifests" / f"{panel_id}.json").read_text())
    assert written == json.loads(json.dumps(out)) and written["lookahead_check"]["problems"] == 0
    assert written["split"]["train"][1] < written["split"]["validation"][0]


def test_panel_specific_rules(raw_files: Path) -> None:
    t01, _ = panels.build("T01", raw_files)
    assert set(t01.problem.series_names) == {"WPU00000000", "WPU01", "WPU03", "WPU05", "WPU10"}
    assert "WPU04" in t01.excluded and "seasonal_naive" in t01.problem.basic
    t02, raw = panels.build("T02", raw_files)
    assert t02.problem.series_names == ("AAA", "BBB")
    assert t02.excluded["EA"] == "an aggregate, not a country"
    assert "20 years" in t02.excluded["CCC"]
    okun = t02.problem.channel_names.index("okun_known")
    assert t02.problem.windows[:, -1, okun].max() == 1.0
    t03, _ = panels.build("T03", raw_files)
    assert t03.problem.series_names == ("AAA", "BBB")
    assert t03.excluded["OECD"] == "an aggregate, not a country" and "DDD" in t03.excluded
    known = t03.problem.channel_names.index("unemployment_known")
    assert set(np.unique(t03.problem.windows[:, :, known])) <= {0.0, 1.0}


def test_liquidity_panel(raw_files: Path, tmp_path: Path) -> None:
    arena = _arena_daily(tmp_path)
    panel, raw = macro.build_t12(raw_files, arena)
    assert panel.problem.series_names == ("US",)
    known = panel.problem.channel_names.index("market_known")
    assert panel.problem.windows[:, :, known].min() == 0.0  # the market file starts later
    assert (
        core.lookahead(
            macro.series_t12, raw, [np.datetime64("1980-01", "M")], "M", macro.T12_TIMING
        )
        == []
    )
    assert (
        macro.series_t12({"liquidity": {"US": (_months("2000-01", 1), np.ones(1))}, "market": {}})
        == []
    )


def test_check_and_record_refuses_a_leak(
    raw_files: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    panel, raw = panels.build("T03", raw_files)

    def leaky(r: Raw) -> list[Series]:
        out = macro.series_t03(r)
        return [
            Series(
                s.name,
                s.periods,
                np.column_stack([s.channels[:, :-1], np.append(s.target[1:], 0.0)]),
                s.target,
            )
            for s in out
        ]

    monkeypatch.setitem(panels.SERIES, "T03", leaky)
    with pytest.raises(core.DataError, match="look-ahead"):
        panels.check_and_record(panel, raw, tmp_path)
    with pytest.raises(ValueError, match="unknown"):
        panels.build("T99")


def test_command_line(
    raw_files: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(core, "PANEL_MANIFESTS", tmp_path / "out")
    monkeypatch.setattr(panels, "build", lambda i: panels.BUILDERS[i](raw_files))
    assert entry.main(["panels", "T02", "--dry-run"]) == 0
    assert "t02_unemployment" in capsys.readouterr().out
    assert not (tmp_path / "out").exists()
    assert len(panels.build_all(["T01"], write=False)) == 1


RECORDED = Path(__file__).resolve().parents[2] / "docs" / "model_selection" / "manifests" / "panels"


@pytest.mark.skipif(not RECORDED.exists(), reason="no panel manifests recorded yet")
def test_recorded_panel_manifests_hold_no_data_values() -> None:
    for path in sorted(RECORDED.glob("T*.json")):
        recorded = json.loads(path.read_text(encoding="utf-8"))
        if recorded["panel"] == "T17":  # a decision layer over N2 and N3 forecasts
            split = recorded["split"]
            assert split["train_end"] < split["validation_end"] and "decision" in recorded
            continue
        assert recorded["panel"] == path.stem and recorded["lookahead_check"]["problems"] == 0
        split = recorded["split"]
        if "seed" in split:  # a cross-section: stratified at random
            assert sum(split["samples"]) == sum(recorded["samples"].values())
        else:
            assert (
                split["train"][1]
                < split["validation"][0]
                <= split["validation"][1]
                < split["test"][0]
            )
        assert set(recorded) >= {"channels", "fingerprint_sha256", "sources", "samples"}
        groups = {c["group"] for c in recorded["channels"]}
        # a text panel's raw input is the sentence itself; its channels are the lexicon shares
        assert groups == ({"E"} if recorded.get("kind") == "text classification" else {"R", "E"})
