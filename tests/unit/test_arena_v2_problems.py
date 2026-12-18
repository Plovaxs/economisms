"""The second arena's problems: the seven builders on the stored data, and on small files whose
faults are made on purpose."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from prometheus.arena.v2 import problems, sources
from tests.unit.test_arena_v2_sources import _bis, _Fake


@pytest.fixture(scope="module")
def stored(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The panels as a download would write them, from the stand-in transport."""
    directory = tmp_path_factory.mktemp("panels")
    sources.fetch_all(directory, transport=_Fake(_bis()), today=date(2026, 12, 16))  # type: ignore[arg-type]
    return directory


def _ordered(problem: problems.Problem) -> None:
    month = problem.target_month
    assert month[problem.train].max() < month[problem.validation].min()
    assert month[problem.validation].max() < month[problem.test].min()
    assert np.all(problem.decision_month < problem.target_month)
    for part in (problem.train, problem.validation, problem.test):
        assert len(np.unique(part)) == len(part)


def test_the_inflation_panel_has_a_series_a_country_and_the_split_of_the_protocol(
    stored: Path,
) -> None:
    panel = problems.inflation_panel(stored)
    assert panel.name == "n1_inflation" and panel.track == "N" and panel.kind == "regression"
    assert panel.series_names == sources.COUNTRIES and panel.n_channels == 3
    assert str(panel.target_month[panel.train].max()) == "2004-12"
    assert str(panel.target_month[panel.validation].max()) == "2011-12"
    assert str(panel.target_month[panel.test].max()) == "2026-09"
    assert set(panel.basic) == {"persistence", "expanding_mean", "mean_12", "seasonal_naive"}
    _ordered(panel)
    some = problems.inflation_panel(stored, countries=("AT", "BE"))
    assert some.series_names == ("AT", "BE") and set(some.series) == {0, 1}


def test_a_country_with_a_gap_in_its_index_is_refused(tmp_path: Path) -> None:
    lines = ["month,AT"]
    for m in sources._months(date(1970, 1, 1), date(1980, 1, 1)):
        if m != date(1975, 6, 1):
            lines.append(f"{m:%Y-%m},{100.0 + m.year + m.month / 12!r}")
        else:
            lines.append(f"{m:%Y-%m},")  # present in the table, empty in the series: a gap
    text = "\n".join(lines) + "\n"
    (tmp_path / sources.CPI_FILE).write_text(text, encoding="utf-8")
    (tmp_path / sources.MANIFEST).write_text(
        json.dumps({sources.CPI_FILE: sources._digest(text.encode())}), encoding="utf-8"
    )
    with pytest.raises(sources.DataError, match="gap in the index"):
        problems.inflation_panel(tmp_path)


@pytest.mark.parametrize("target", ["volatility", "return"])
def test_the_market_panels_have_three_regions_and_twelve_industries(
    stored: Path, target: str
) -> None:
    panel = problems.market_panel(target, stored)  # type: ignore[arg-type]
    assert panel.name == ("n2_volatility" if target == "volatility" else "n3_return")
    assert len(panel.series_names) == 15 and panel.n_channels == 4
    assert panel.target_channel == (0 if target == "volatility" else 3)
    assert ("zero" in panel.basic) is (target == "return")
    assert set(panel.daily) == set(range(15))
    _ordered(panel)


def test_monthly_summaries_skip_months_with_too_few_days() -> None:
    days = np.arange(np.datetime64("2000-01-03"), np.datetime64("2000-03-01"))
    days = days[days.astype("datetime64[D]").astype(int) % 7 < 5]
    simple = np.full(len(days), 0.001)
    free = {d: 0.0001 for d in days.astype(object).tolist()}
    kept = problems.monthly_from_daily(days[:-12], simple[:-12], free)
    assert len(kept["month"]) == 1  # the second month has fewer than MIN_DAYS days
    assert kept["excess"][0] < kept["total"][0]
    assert kept["log_rv"][0] < kept["log_rv_5"][0] + 5.0


def test_a_problem_whose_arrays_do_not_line_up_is_refused(stored: Path) -> None:
    panel = problems.inflation_panel(stored, countries=("AT",))
    with pytest.raises(ValueError, match="does not align"):
        replace(panel, series=panel.series[:-1])
    broken = panel.windows.copy()
    broken[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        replace(panel, windows=broken)
    with pytest.raises(ValueError, match="need samples"):
        replace(panel, train=np.arange(0))
    with pytest.raises(ValueError, match="must precede"):
        replace(panel, decision_month=panel.target_month)


def test_a_series_that_never_trains_cannot_be_scaled(stored: Path) -> None:
    panel = problems.inflation_panel(stored, countries=("AT", "BE"))
    only = panel.train[panel.series[panel.train] == 0]
    with pytest.raises(ValueError, match="never trains"):
        problems.scaled(panel, only)


def test_development_cuts_every_series_before_the_first_test_target(stored: Path) -> None:
    panel = problems.inflation_panel(stored, countries=("AT",))
    cut = problems.development(panel)
    first = panel.target_month[panel.test].min()
    assert len(cut.test) == 0 and cut.target_month.max() < first
    months, _ = cut.values[0]
    assert months.max() < first
    assert problems.development(cut) is cut  # nothing left to remove


def test_an_unknown_problem_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown problem"):
        problems.build("n9_nothing")


@pytest.mark.parametrize("name", [*problems.PANELS, *problems.EXPLORATORY])
def test_every_problem_of_the_study_builds_from_the_stored_data(name: str) -> None:
    if not (sources.DATA_DIR / sources.MANIFEST).is_file():
        pytest.skip("the panels are not in this checkout")
    problem = problems.build(name)
    assert problem.name == name and len(problem.test) and len(problem.validation)
    _ordered(problem)
    assert problem.track == ("N" if name in problems.PANELS else "E")
    assert (problem.kind == "classification") is (name == "e_recession")
    assert (problem.target_channel is None) is (name == "e_recession")
    if name == "e_recession":
        assert set(np.unique(problem.target)) == {0.0, 1.0} and "base_rate" in problem.basic
    elif name in ("e_market_return", "n3_return"):
        assert "zero" in problem.basic
    data = problems.scaled(problem)
    assert np.isfinite(data.x).all() and np.isfinite(data.y).all()
    # scaling reads the training samples only: a copy with another test target gives the same
    moved = problem.target.copy()
    moved[problem.test] += 1000.0
    other = problems.scaled(replace(problem, target=moved))
    assert np.array_equal(other.center, data.center) and np.array_equal(other.scale, data.scale)
