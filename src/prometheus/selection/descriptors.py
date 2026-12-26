"""Task descriptors of PROTOCOL_ATLAS.md section 4, computed from each panel's training part only.

`python -m prometheus.selection.descriptors` builds every Track T panel (its fingerprint checked
against its manifest, the test part removed) and writes
`docs/model_selection/manifests/descriptors.json`. The file sits beside the panel manifests, not
inside them, because the panel builders rewrite their manifests. It is written once, before any
track T test prediction; a second run that would change it refuses.

Definitions (section 4), per panel:

- `log_n`: log of the number of training samples.
- `series`: number of series (entities).
- `periods_per_year`: 12, 4 or 1 (and 252 for the daily T16; cross-section and text: None).
- `predictability`: 1 minus the residual variance of an AR model (order by BIC, at most one year of
  lags) over the target's variance, mean over series.
- `nonlinearity`: share of series whose AR residuals reject independence in the BDS test (dimension
  2, distance 0.7 standard deviations, 5%).
- `persistence`: first-order autocorrelation of the target, mean over series.
- `tails`: excess kurtosis of the target, median over series.
- `seasonality`: share of the target's variance explained by calendar-month (quarterly panels:
  quarter) dummies, mean over series; None for annual panels.
- `inputs`: channels times window length.

A series enters the time-series descriptors when its training part has at least `MIN_LENGTH`
values and a non-zero variance. Its values are taken in target-date order; a missing period is
skipped, not filled.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from prometheus.selection import trackt
from prometheus.selection.panels import core

OUTPUT = core.PANEL_MANIFESTS.parent / "descriptors.json"
PERIODS = {"M": 12, "Q": 4, "A": 1, "D": 252}
MIN_LENGTH = 20
BDS_DISTANCE, BDS_LEVEL = 0.7, 0.05
CROSS_SECTION = ("T11", "T15")
NAMES = (
    "log_n",
    "series",
    "periods_per_year",
    "predictability",
    "nonlinearity",
    "persistence",
    "tails",
    "seasonality",
    "inputs",
)


class DescriptorError(RuntimeError):
    pass


# --- one series ---------------------------------------------------------------------------------


def ar_fit(y: np.ndarray, max_lags: int) -> tuple[int, np.ndarray, np.ndarray]:
    """AR order by BIC over 0..max_lags (every order fitted on the same sample), its residuals
    and that sample."""
    y = np.asarray(y, dtype=float)
    top = max(0, min(max_lags, (len(y) - 10) // 3))
    sample = y[top:]
    n = len(sample)
    best: tuple[float, int, np.ndarray] | None = None
    for p in range(top + 1):
        x = np.column_stack([np.ones(n), *(y[top - k : len(y) - k] for k in range(1, p + 1))])
        beta, *_ = np.linalg.lstsq(x, sample, rcond=None)
        residuals = sample - x @ beta
        variance = float(np.mean(residuals**2))
        bic = n * math.log(max(variance, 1e-300)) + (p + 1) * math.log(n)
        if best is None or bic < best[0]:
            best = (bic, p, residuals)
    if best is None:  # pragma: no cover - range(top + 1) is never empty
        raise DescriptorError("no AR order fitted")
    return best[1], best[2], sample


def bds_rejects(residuals: np.ndarray) -> bool | None:
    """Whether the BDS test (dimension 2) rejects independence at 5%; None when it cannot run."""
    from statsmodels.tsa.stattools import bds

    if np.std(residuals) == 0:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            _, p = bds(residuals, max_dim=2, distance=BDS_DISTANCE)
        except (ValueError, ZeroDivisionError, FloatingPointError):  # pragma: no cover
            return None
    p_value = float(np.asarray(p).ravel()[0])
    return None if not math.isfinite(p_value) else p_value < BDS_LEVEL


def seasonal_share(y: np.ndarray, season: np.ndarray) -> float:
    """R squared of season dummies."""
    total = float(np.sum((y - y.mean()) ** 2))
    fitted = np.zeros_like(y)
    for s in np.unique(season):
        mask = season == s
        fitted[mask] = y[mask].mean()
    return float(1 - np.sum((y - fitted) ** 2) / total)


def excess_kurtosis(y: np.ndarray) -> float:
    centred = y - y.mean()
    return float(np.mean(centred**4) / np.mean(centred**2) ** 2 - 3.0)


def autocorrelation(y: np.ndarray) -> float:
    centred = y - y.mean()
    return float(np.sum(centred[1:] * centred[:-1]) / np.sum(centred**2))


def series_descriptors(y: np.ndarray, season: np.ndarray | None, max_lags: int) -> dict[str, Any]:
    _, residuals, sample = ar_fit(y, max_lags)
    return {
        "predictability": float(1 - np.var(residuals) / np.var(sample)),
        "nonlinear": bds_rejects(residuals),
        "persistence": autocorrelation(y),
        "tails": excess_kurtosis(y),
        "seasonality": None if season is None else seasonal_share(y, season),
    }


# --- one panel ----------------------------------------------------------------------------------


def _season(months: np.ndarray, frequency: str) -> np.ndarray | None:
    if frequency == "A":
        return None
    month = months.astype("datetime64[M]").astype(np.int64) % 12
    return month // 3 if frequency == "Q" else month


def time_series(problem: Any, frequency: str) -> dict[str, Any]:
    """The time-series descriptors from the training rows of a built (development) problem."""
    rows = np.asarray(problem.train)
    per_series = []
    for s in np.unique(problem.series[rows]):
        mine = rows[problem.series[rows] == s]
        mine = mine[np.argsort(problem.target_month[mine], kind="stable")]
        y = np.asarray(problem.target[mine], dtype=float)
        if len(y) < MIN_LENGTH or np.var(y) == 0:
            continue
        season = _season(problem.target_month[mine], frequency)
        per_series.append(series_descriptors(y, season, PERIODS[frequency]))
    if not per_series:
        raise DescriptorError(f"{problem.name}: no series long enough for the descriptors")
    tested = [d["nonlinear"] for d in per_series if d["nonlinear"] is not None]
    seasons = [d["seasonality"] for d in per_series if d["seasonality"] is not None]
    return {
        "predictability": float(np.mean([d["predictability"] for d in per_series])),
        "nonlinearity": float(np.mean(tested)) if tested else None,
        "persistence": float(np.mean([d["persistence"] for d in per_series])),
        "tails": float(np.median([d["tails"] for d in per_series])),
        "seasonality": float(np.mean(seasons)) if seasons else None,
        "series_used": len(per_series),
        "series_bds_tested": len(tested),
    }


def panel_descriptors(entry: Mapping[str, Any], built: Any) -> dict[str, Any]:
    """Descriptors of one panel from its manifest entry and its development build."""
    panel = str(entry["panel"])
    frequency = entry.get("frequency")
    out: dict[str, Any] = {
        "fingerprint_sha256": entry["fingerprint_sha256"],
        "log_n": math.log(len(built.train)),
        "series": len(entry["series"]) if entry.get("series") else None,
        "periods_per_year": None if panel in CROSS_SECTION else PERIODS[str(frequency)],
        "inputs": (
            None
            if panel == trackt.TEXT_PANEL
            else len(entry["channels"]) * int(entry["window_periods"])
        ),
    }
    empty = dict.fromkeys(
        ("predictability", "nonlinearity", "persistence", "tails", "seasonality"), None
    )
    if panel in CROSS_SECTION:
        out.update(empty)
        out["not_defined"] = "cross-section or text: no time order (section 4)"
    else:
        out.update(time_series(built, str(frequency)))
    return out


# --- every panel --------------------------------------------------------------------------------


def compute(
    entries: Sequence[Mapping[str, Any]], load: Callable[[str], Any] | None = None
) -> dict[str, Any]:
    load = trackt.load if load is None else load
    panels = {}
    for entry in entries:
        panel = str(entry["panel"])
        if panel in trackt.LEFT_OUT:
            continue
        panels[panel] = panel_descriptors(entry, load(panel))
        print(f"{panel}: done", flush=True)
    return {
        "protocol": "PROTOCOL_ATLAS.md section 4",
        "computed_from": "training parts only, panels rebuilt with their fingerprints checked "
        "and the test part removed (trackt.load)",
        "left_out": dict(trackt.LEFT_OUT),
        "names": list(NAMES),
        "panels": panels,
    }


def same(a: Any, b: Any) -> bool:
    """Equal, with numbers equal to 1e-9 relative (thread counts change the last digits)."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, float) or isinstance(b, float):
        both = isinstance(a, int | float) and isinstance(b, int | float)
        return both and math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12)
    return bool(a == b)


def write(result: Mapping[str, Any], path: Path = OUTPUT, today: str | None = None) -> Path:
    """Write once: an existing file with different descriptors is never replaced."""
    if path.exists():
        old = json.loads(path.read_text("utf-8"))
        if not same(old.get("panels"), json.loads(json.dumps(result["panels"]))):
            raise DescriptorError(f"{path} exists with other descriptors; it is never rewritten")
        return path
    stamped = {"written": today or dt.date.today().isoformat(), **result}
    path.write_text(json.dumps(stamped, indent=1, sort_keys=True) + "\n", "utf-8")
    return path


def main(manifests: Path | None = None, path: Path = OUTPUT) -> int:
    folder = core.PANEL_MANIFESTS if manifests is None else manifests
    entries = [json.loads(p.read_text("utf-8")) for p in sorted(folder.glob("*.json"))]
    print(f"written {write(compute(entries), path)}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
