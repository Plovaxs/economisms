"""Track T panel group 4 (T09 crises, T10 public debt, T11 credit-card default) on synthetic data.

The layouts follow the real files (JST R6 as Stata 118, Laeven-Valencia Table A1 as CSV, the UCI
credit-card CSV in its Kaggle zip); every value comes from `track_t_synthetic`.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from prometheus.selection import __main__ as entry
from prometheus.selection import panels
from prometheus.selection.panels import core, credit, history
from tests.unit import track_t_synthetic as synthetic


@pytest.fixture(scope="module")
def payloads() -> dict[str, bytes]:
    return {
        history.JST_FILE: synthetic.jst_dta(),
        history.LV_FILE: synthetic.laeven_valencia(),
        credit.CARDS_FILE: synthetic.credit_cards(),
    }


@pytest.fixture
def data(tmp_path: Path, payloads: dict[str, bytes], monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "data"
    folder.mkdir()
    listing = {}
    for name, payload in payloads.items():
        (folder / name).write_bytes(payload)
        listing[name] = {"sha256": hashlib.sha256(payload).hexdigest()}
    manifest = tmp_path / "track_t_data.json"
    manifest.write_text(json.dumps({"files": listing}), encoding="utf-8")
    monkeypatch.setattr(core, "DATA_MANIFEST", manifest)
    return folder


def test_the_stata_reader_matches_pandas(payloads: dict[str, bytes]) -> None:
    payload = payloads[history.JST_FILE]
    mine = history.read_stata(payload)
    reference = pd.read_stata(io.BytesIO(payload), convert_categoricals=False)
    assert list(mine) == list(reference.columns)
    for name in reference.columns:
        if isinstance(mine[name][0], str):
            assert mine[name] == reference[name].tolist()
            continue
        ours = np.array([np.nan if v is None else v for v in mine[name]], dtype=float)
        assert np.array_equal(ours, reference[name].to_numpy(float), equal_nan=True), name
    assert None in mine["crisisJST"] and None in mine["tloans"]


def test_the_stata_reader_refuses_what_it_was_not_written_for(payloads: dict[str, bytes]) -> None:
    with pytest.raises(core.DataError, match="not a Stata 118"):
        history.read_stata(b"<stata_dta><header><release>117</release>")
    payload = payloads[history.JST_FILE]
    broken = payload[:52] + b"XXX" + payload[55:]
    with pytest.raises(core.DataError, match="header"):
        history.read_stata(broken)
    out = io.BytesIO()
    pd.DataFrame({"note": ["x" * 3000]}).to_stata(
        out, write_index=False, version=118, convert_strl=["note"]
    )
    with pytest.raises(core.DataError, match="strL"):
        history.read_stata(out.getvalue())
    short = payload[: len(payload) // 2]
    with pytest.raises(core.DataError, match="data section"):
        history.read_stata(short)


def test_jst_needs_consecutive_years_and_every_variable() -> None:
    gap = synthetic.jst_dta(countries=("USA",), first=1900, last=1905)
    table = pd.read_stata(io.BytesIO(gap))
    out = io.BytesIO()
    table[table.year != 1902].to_stata(out, write_index=False, version=118)
    with pytest.raises(core.DataError, match="not consecutive"):
        history.read_jst(out.getvalue())
    out = io.BytesIO()
    table.drop(columns=["debtgdp"]).to_stata(out, write_index=False, version=118)
    with pytest.raises(core.DataError, match="lacks"):
        history.read_jst(out.getvalue())


def test_laeven_valencia_labels_start_in_1970_and_need_every_country() -> None:
    labels = history.read_lv(synthetic.laeven_valencia(), 2021)
    years, usa = labels["USA"]
    assert str(years[0]) == "1970-01" and str(years[-1]) == "2021-01"
    assert usa[years == np.datetime64("1988-01")].item() == 1.0
    assert labels["AUS"][1].sum() == 0.0 and labels["CAN"][1].sum() == 0.0
    missing = synthetic._csv([{"country": "Germany", "start": "2008", "end": "2009"}])
    with pytest.raises(core.DataError, match="lacks"):
        history.read_lv(missing, 2021)


def test_within_two_years_settles_only_what_is_known() -> None:
    nan = np.nan
    starts = np.array([0.0, 1.0, 0.0, 0.0, nan, 0.0, 1.0])
    following = np.array([1.0, 0.0, 0.0, nan, 0.0, nan, nan])
    got = history.within_two_years(starts, following)
    assert got[:3].tolist() == [1.0, 1.0, 0.0]
    assert np.isnan(got[3]) and np.isnan(got[4]) and np.isnan(got[5]) and got[6] == 1.0


def test_years_since_a_crisis_are_capped() -> None:
    got = history._years_since(np.array([0.0, 1.0, 0.0, 0.0] + [0.0] * 30))
    assert got[0] == history.YEARS_SINCE_CAP and got[1:4].tolist() == [0.0, 1.0, 2.0]
    assert got[-1] == history.YEARS_SINCE_CAP


@pytest.mark.parametrize("panel_id", ["T09", "T09_lv", "T10"])
def test_annual_panels_build_without_lookahead(data: Path, panel_id: str) -> None:
    panel, raw = panels.build(panel_id, data)
    entry_ = panels.check_and_record(panel, raw, write=False)
    assert entry_["lookahead_check"]["problems"] == 0 and entry_["frequency"] == "A"
    problem = panel.problem
    assert set(problem.series_names) == set(synthetic.JST_COUNTRIES)
    # split by year: a year is in one part for every country
    parts = [
        set(problem.target_month[rows].tolist())
        for rows in (problem.train, problem.validation, problem.test)
    ]
    assert not (parts[0] & parts[1] or parts[1] & parts[2] or parts[0] & parts[2])
    assert np.isfinite(problem.windows).all()


def test_t09_labels_are_starts_within_two_years_and_the_rules_read_them_late(data: Path) -> None:
    panel, raw = panels.build("T09", data)
    problem = panel.problem
    assert problem.kind == "classification" and problem.target_channel is None
    for s, country in enumerate(problem.series_names):
        periods, starts = raw["jst"][f"{country}/crisisJST"]
        lookup = dict(zip(periods.astype(str).tolist(), starts.tolist(), strict=True))
        rows = np.flatnonzero(problem.series == s)
        for i in rows[::7]:
            year = int(str(problem.target_month[i])[:4])
            expected = max(lookup[f"{year}-01"], lookup[f"{year + 1}-01"])
            assert problem.target[i] == expected
            decision = int(str(problem.decision_month[i])[:4])
            late = max(lookup[f"{decision - 1}-01"], lookup[f"{decision}-01"])
            assert problem.basic["persistence"][i] == late  # known at the end of the decision year
    assert set(problem.basic) == {"persistence", "expanding_mean", "mean_3", "zero"}


def test_t09_lv_starts_with_the_laeven_valencia_coverage(data: Path) -> None:
    panel, _ = panels.build("T09_lv", data)
    first = panel.problem.target_month.min()
    assert first >= np.datetime64(f"{history.LV_FIRST_YEAR + 2}-01", "M")
    assert history.LV_FILE in panel.sources


def test_t10_forecasts_the_debt_change(data: Path) -> None:
    panel, raw = panels.build("T10", data)
    problem = panel.problem
    assert problem.target_channel == 0
    country = problem.series_names[0]
    periods, debt = raw["jst"][f"{country}/debtgdp"]
    rows = np.flatnonzero(problem.series == 0)
    year = problem.target_month[rows[5]]
    at = int(np.flatnonzero(periods == year)[0])
    assert np.isclose(problem.target[rows[5]], 100.0 * (debt[at] - debt[at - 1]))
    assert np.isclose(problem.windows[rows[5], -1, 0], 100.0 * (debt[at - 1] - debt[at - 2]))
    assert "primary balance" in panel.omitted_inputs


def test_t11_is_a_stratified_cross_section(data: Path) -> None:
    panel, raw = panels.build("T11", data)
    entry_ = panels.check_and_record(panel, raw, write=False)
    problem = panel.problem
    assert raw == {} and entry_["lookahead_check"]["cuts"] == []
    assert entry_["split"]["seed"] == 0 and sum(entry_["split"]["samples"]) == 600
    for label in (0.0, 1.0):
        n = int(np.sum(problem.target == label))
        assert np.sum(problem.target[problem.train] == label) == np.floor(0.6 * n + 0.5)
    assert np.allclose(problem.basic["base_rate"], problem.target[problem.train].mean())
    assert problem.windows.shape == (600, 6, len(credit.T11_CHANNELS))
    table = credit.read_cards(data.joinpath(credit.CARDS_FILE).read_bytes())
    assert np.array_equal(problem.windows[:, -1, 0], table["PAY_0"])  # September is last
    names = [c.name for c in credit.T11_CHANNELS]
    ratio, known = names.index("payment_ratio"), names.index("history_known")
    assert np.all(problem.windows[:, 0, ratio] == 0.0) and np.all(problem.windows[:, 0, known] == 0)
    owed_nothing = table["BILL_AMT4"] <= 0  # June's statement, read in July (month 4 of 6)
    assert np.all(problem.windows[owed_nothing, 3, ratio] == 1.0)
    assert np.all(problem.windows[:, :, ratio] <= credit.RATIO_CAP)


def test_t11_refuses_bad_rows() -> None:
    good = synthetic.credit_cards(20)
    text = core.zip_member(good, credit.CARDS_MEMBER).decode()
    broken = synthetic._zip({credit.CARDS_MEMBER: text.replace(",1\n", ",2\n", 1).encode()})
    with pytest.raises(core.DataError, match="0/1"):
        credit.read_cards(broken)
    lines = text.splitlines()
    lines[1] = ",".join(["1", "abc", *lines[1].split(",")[2:]])
    with pytest.raises(core.DataError, match="not a number"):
        credit.read_cards(synthetic._zip({credit.CARDS_MEMBER: "\n".join(lines).encode()}))
    with pytest.raises(core.DataError, match="missing columns"):
        credit.read_cards(synthetic._zip({credit.CARDS_MEMBER: b"ID,LIMIT_BAL\n1,2\n"}))


def test_a_stratified_split_needs_enough_samples() -> None:
    with pytest.raises(core.DataError, match="too few"):
        core.stratified_split(np.array([0.0, 1.0]))


def test_the_command_line_prints_a_cross_section(
    data: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(panels, "build", lambda i: panels.BUILDERS[i](data))
    assert entry.main(["panels", "T11", "--dry-run"]) == 0
    assert "stratified split, seed 0" in capsys.readouterr().out
