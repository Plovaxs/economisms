"""Task descriptors (PROTOCOL_ATLAS.md section 4) on synthetic series."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from prometheus.selection import descriptors as d
from prometheus.selection import trackt


def _ar1(n: int, phi: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = phi * y[t - 1] + rng.normal()
    return y


def _problem(series: list[np.ndarray], start: str = "1990-01") -> SimpleNamespace:
    target, ids, months = [], [], []
    for s, y in enumerate(series):
        target.append(y)
        ids.append(np.full(len(y), s))
        months.append(np.datetime64(start, "M") + np.arange(len(y)))
    order = np.random.default_rng(0).permutation(sum(len(y) for y in series))  # rows unordered
    return SimpleNamespace(
        name="p",
        train=np.arange(len(order)),
        target=np.concatenate(target)[order],
        series=np.concatenate(ids)[order],
        target_month=np.concatenate(months)[order],
    )


def test_ar_order_and_predictability_follow_the_process() -> None:
    strong = d.series_descriptors(_ar1(600, 0.8, 1), None, 12)
    noise = d.series_descriptors(np.random.default_rng(2).normal(size=600), None, 12)
    assert strong["predictability"] > 0.5 > noise["predictability"] >= 0.0
    assert strong["persistence"] == pytest.approx(0.8, abs=0.1)
    assert d.ar_fit(np.random.default_rng(3).normal(size=400), 4)[0] == 0
    assert d.ar_fit(_ar1(400, 0.9, 4), 4)[0] >= 1


def test_bds_tails_and_seasons() -> None:
    rng = np.random.default_rng(5)
    assert d.bds_rejects(rng.normal(size=500)) is False
    z = rng.normal(size=1500)
    arch = z * np.sqrt(0.2 + 0.7 * np.concatenate([[0.0], z[:-1] ** 2]))
    assert d.bds_rejects(arch) is True
    assert d.bds_rejects(np.zeros(50)) is None
    assert d.excess_kurtosis(rng.normal(size=20000)) == pytest.approx(0.0, abs=0.15)
    months = np.arange(240) % 12
    seasonal = np.where(months == 0, 5.0, 0.0) + rng.normal(scale=0.1, size=240)
    assert d.seasonal_share(seasonal, months) > 0.9


def test_time_series_descriptors_of_a_panel() -> None:
    problem = _problem([_ar1(200, 0.5, 6), _ar1(200, 0.5, 7), np.zeros(200), np.ones(10)])
    out = d.time_series(problem, "M")
    assert out["series_used"] == 2  # constant and short series are left out
    assert 0.2 < out["persistence"] < 0.8
    assert out["seasonality"] is not None
    quarterly = d.time_series(problem, "Q")
    assert quarterly["seasonality"] is not None
    assert d.time_series(problem, "A")["seasonality"] is None
    with pytest.raises(d.DescriptorError, match="no series"):
        d.time_series(_problem([np.zeros(100)]), "M")


def _entry(panel: str, **extra: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "panel": panel,
        "frequency": "M",
        "series": ["a", "b"],
        "channels": [{}, {}, {}],
        "window_periods": 12,
        "fingerprint_sha256": "f" * 64,
    }
    base.update(extra)
    return base


def test_compute_and_write_once(tmp_path: Path) -> None:
    problem = _problem([_ar1(120, 0.3, 8), _ar1(120, 0.3, 9)])
    text = SimpleNamespace(train=np.arange(50))
    built = {"T01": problem, "T15": text, "T11": problem}
    entries = [
        _entry("T01"),
        _entry("T11", series=["x"]),
        _entry("T15", frequency=None, series=[]),
        _entry("T17"),
    ]
    result = d.compute(entries, built.__getitem__)
    panels = result["panels"]
    assert set(panels) == {"T01", "T11", "T15"}  # T17 is left out
    assert panels["T01"]["inputs"] == 36 and panels["T01"]["periods_per_year"] == 12
    assert panels["T01"]["log_n"] == pytest.approx(math.log(240))
    assert panels["T15"]["inputs"] is None and panels["T15"]["series"] is None
    assert panels["T11"]["persistence"] is None and "not_defined" in panels["T11"]
    path = tmp_path / "descriptors.json"
    d.write(result, path, today="2026-12-26")
    assert json.loads(path.read_text("utf-8"))["written"] == "2026-12-26"
    nudged = json.loads(json.dumps(result))
    nudged["panels"]["T01"]["persistence"] *= 1 + 1e-12  # last digits only: accepted
    assert d.write(nudged, path) == path
    nudged["panels"]["T01"]["persistence"] += 0.1
    with pytest.raises(d.DescriptorError, match="never rewritten"):
        d.write(nudged, path)


def test_same_compares_numbers_with_a_tolerance() -> None:
    assert d.same({"a": [1, 2], "b": 1.0}, {"a": [1, 2], "b": 1.0 + 1e-13})
    assert not d.same({"a": 1.0}, {"b": 1.0})
    assert not d.same(1.0, "1.0")
    assert not d.same(None, 0.5)


def test_main_reads_manifests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "panels"
    folder.mkdir()
    (folder / "T01.json").write_text(json.dumps(_entry("T01")), "utf-8")
    problem = _problem([_ar1(120, 0.3, 10)])
    monkeypatch.setattr(trackt, "load", lambda panel: problem)
    out = tmp_path / "descriptors.json"
    assert d.main(folder, out) == 0
    assert "T01" in json.loads(out.read_text("utf-8"))["panels"]
