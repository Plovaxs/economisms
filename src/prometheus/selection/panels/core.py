"""What every track T panel shares: raw-file checks, the split rule, the look-ahead check, and the
step that turns aligned series into the second arena's `Problem`, which every model reads unchanged.

Protocol: docs/model_selection/PROTOCOL_PANELS.md, sections 2, 4 and 8.

A builder turns raw data (`Raw`: source -> entity -> (periods, values)) into `Series`: per entity,
consecutive periods, the channels known at each period and the series whose next value is the
target. Row t of the channels may use only raw values whose period is at most t (`lookahead`
checks this by rebuilding from truncated raw data). Samples need every channel of their window to
be finite, so an input's burn-in trims samples; an input from another source that an entity lacks
does not trim anything, it is zero with an availability channel beside it. Samples are therefore
the same with and without the theory inputs, and the TE ablation (`r_only`) only drops channels.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

import numpy as np

from prometheus.arena.v2.problems import Problem

ROOT = Path(__file__).resolve().parents[4]
DATA = ROOT / "track_t_data"
DATA_MANIFEST = ROOT / "docs" / "model_selection" / "manifests" / "track_t_data.json"
PANEL_MANIFESTS = ROOT / "docs" / "model_selection" / "manifests" / "panels"
PROTOCOL = "docs/model_selection/PROTOCOL_PANELS.md"

Frequency = Literal["M", "Q", "A"]
STEP: Mapping[str, int] = {"M": 1, "Q": 3, "A": 12}
"""Months per period."""
WINDOW: Mapping[str, int] = {"M": 36, "Q": 16, "A": 10}
LOOKBACKS: Mapping[str, tuple[int, ...]] = {
    "M": (6, 12, 24, 36),
    "Q": (4, 8, 12, 16),
    "A": (3, 5, 10),
}
YEAR: Mapping[str, int] = {"M": 12, "Q": 4, "A": 1}
TRAIN, VALIDATION = 0.6, 0.2

Raw = Mapping[str, Mapping[str, tuple[np.ndarray, np.ndarray]]]
"""source -> entity -> (periods as datetime64[M], values)."""


class DataError(ValueError):
    pass


def checked_bytes(name: str, data_dir: Path = DATA, manifest: Path | None = None) -> bytes:
    """A raw file, after its SHA-256 has been checked against the download manifest."""
    manifest = manifest or DATA_MANIFEST
    files = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    if name not in files:
        raise DataError(f"{name}: not in {manifest.name}")
    payload = (data_dir / name).read_bytes()
    if hashlib.sha256(payload).hexdigest() != files[name]["sha256"]:
        raise DataError(f"{name}: does not match {manifest.name}")
    return payload


MAX_MEMBER_BYTES = 200_000_000


def zip_member(payload: bytes, name: str) -> bytes:
    """One file of a checked zip archive, refusing a member larger than `MAX_MEMBER_BYTES`."""
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        try:
            info = archive.getinfo(name)
        except KeyError as error:
            raise DataError(f"{name}: not in the archive") from error
        if info.file_size > MAX_MEMBER_BYTES:
            raise DataError(f"{name}: larger than {MAX_MEMBER_BYTES} bytes")
        return archive.read(info)


def source_digests(names: Sequence[str], manifest: Path | None = None) -> dict[str, str]:
    files = json.loads((manifest or DATA_MANIFEST).read_text(encoding="utf-8"))["files"]
    return {name: str(files[name]["sha256"]) for name in names}


def period(text: str) -> np.datetime64:
    """'2001-07', '2001-Q3' (its first month), '2001' (January) or '200107' as datetime64[M]."""
    text = text.strip()
    if len(text) == 7 and text[4] == "-" and text[5] == "Q":
        quarter = int(text[6])
        if not 1 <= quarter <= 4:
            raise DataError(f"bad quarter {text!r}")
        return np.datetime64(f"{text[:4]}-{3 * quarter - 2:02d}", "M")
    if len(text) == 6 and text.isdigit():
        return np.datetime64(f"{text[:4]}-{text[4:]}", "M")
    if len(text) == 4 and text.isdigit():
        return np.datetime64(f"{text}-01", "M")
    return np.datetime64(text, "M")


def ordered(
    pairs: Mapping[np.datetime64, float] | Sequence[tuple[np.datetime64, float]],
) -> tuple[np.ndarray, np.ndarray]:
    """(periods, values) sorted by period; a repeated period is an error."""
    items = list(pairs.items()) if isinstance(pairs, Mapping) else list(pairs)
    periods = np.array([p for p, _ in items], dtype="datetime64[M]")
    if len(np.unique(periods)) != len(periods):
        raise DataError("a period appears twice")
    order = np.argsort(periods)
    return periods[order], np.array([v for _, v in items], dtype=float)[order]


def on_grid(periods: np.ndarray, values: np.ndarray, step: int) -> tuple[np.ndarray, np.ndarray]:
    """Every period from the first to the last finite value, NaN where a value is missing.

    A missing value is never filled in: filling it would use the value after it.
    """
    good = np.isfinite(values)
    periods, values = periods[good].astype("datetime64[M]"), values[good]
    if not len(periods):
        return periods, values
    if np.any(periods.astype(int) % step != periods[0].astype(int) % step):
        raise DataError("periods are not on one grid")
    grid = np.arange(periods[0], periods[-1] + np.timedelta64(1, "M"), np.timedelta64(step, "M"))
    out = np.full(len(grid), np.nan)
    out[(periods - periods[0]).astype(int) // step] = values
    return grid, out


def inner_gaps(values: np.ndarray) -> int:
    """Missing values between the first and the last known one."""
    known = np.flatnonzero(np.isfinite(values))
    return int(np.isnan(values[known[0] : known[-1] + 1]).sum()) if len(known) else 0


def is_country(code: str) -> bool:
    """ISO 3166 alpha-3 codes only; the aggregates in these files (EA, EU, G7, G20, OECD, OECDE,
    USMCA) have other lengths or digits."""
    return len(code) == 3 and code.isalpha() and code.isupper()


@dataclass(frozen=True)
class Timing:
    """When a source's value is published: `lag_months` after the end of its own period."""

    frequency: Frequency
    lag_months: int = 0

    def published(self, periods: np.ndarray) -> np.ndarray:
        shift = STEP[self.frequency] - 1 + self.lag_months
        return periods.astype("datetime64[M]") + np.timedelta64(shift, "M")


def truncate(raw: Raw, end: np.datetime64, timing: Mapping[str, Timing]) -> Raw:
    """Raw data as it stood at the end of month `end`: values published later are removed."""
    out: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for source, entities in raw.items():
        out[source] = {}
        for entity, (periods, values) in entities.items():
            keep = timing[source].published(periods) <= end
            out[source][entity] = (periods[keep], values[keep])
    return out


@dataclass(frozen=True)
class Channel:
    name: str
    group: Literal["R", "E"]
    definition: str
    scaled: bool = True


@dataclass(frozen=True)
class Series:
    name: str
    periods: np.ndarray
    """Consecutive periods, datetime64[M]."""
    channels: np.ndarray
    """(T, C): row t holds what is known when the forecast is made at period t."""
    target: np.ndarray
    """(T,): the series whose next value is the target."""


@dataclass(frozen=True)
class Split:
    gap: int
    train: tuple[str, str]
    validation: tuple[str, str]
    test: tuple[str, str]
    dates: int

    def as_dict(self) -> dict[str, object]:
        return {
            "rule": "first 60% of target dates train, next 20% validation, rest test; rounded "
            "half up to whole periods; the first `gap` dates of validation and of test dropped",
            "gap_periods": self.gap,
            "target_dates": self.dates,
            "train": list(self.train),
            "validation": list(self.validation),
            "test": list(self.test),
        }


@dataclass(frozen=True)
class StratifiedSplit:
    """A cross-section's split (protocol section 2, exceptions): random within each class."""

    seed: int
    counts: tuple[int, int, int]

    def as_dict(self) -> dict[str, object]:
        return {
            "rule": "no time order: 60/20/20 drawn at random within each class (stratified), "
            "rounded half up per class",
            "seed": self.seed,
            "samples": list(self.counts),
        }


def stratified_split(
    labels: np.ndarray, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, StratifiedSplit]:
    """Indices of the training, validation and test parts, each class split 60/20/20."""
    rng = np.random.default_rng(seed)
    parts: tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]] = ([], [], [])
    for value in np.unique(labels):
        rows = rng.permutation(np.flatnonzero(labels == value))
        n_train = math.floor(TRAIN * len(rows) + 0.5)
        n_validation = math.floor(VALIDATION * len(rows) + 0.5)
        parts[0].append(rows[:n_train])
        parts[1].append(rows[n_train : n_train + n_validation])
        parts[2].append(rows[n_train + n_validation :])
    train, validation, test = (np.sort(np.concatenate(p)) for p in parts)
    if not (len(train) and len(validation) and len(test)):
        raise DataError(f"{len(labels)} samples are too few to split")
    return train, validation, test, StratifiedSplit(seed, (len(train), len(validation), len(test)))


def split_dates(target_periods: np.ndarray, gap: int = 1) -> Split:
    """Protocol section 2: split by target date, 60/20/20, with a gap of one horizon."""
    dates = np.unique(target_periods)
    n = len(dates)
    n_train = math.floor(TRAIN * n + 0.5)
    n_validation = math.floor(VALIDATION * n + 0.5)
    validation = dates[n_train + gap : n_train + n_validation]
    test = dates[n_train + n_validation + gap :]
    if not (n_train and len(validation) and len(test)):
        raise DataError(f"{n} target dates are too few to split")

    def span(part: np.ndarray) -> tuple[str, str]:
        return str(part[0]), str(part[-1])

    return Split(gap, span(dates[:n_train]), span(validation), span(test), n)


def basic_rules(
    values: np.ndarray, t: np.ndarray, year: int, *, seasonal: bool, zero: bool
) -> dict[str, np.ndarray]:
    """Forecasts of values[t + 1] made from values[: t + 1] alone (missing values skipped)."""
    finite = np.isfinite(values)
    total = np.cumsum(np.where(finite, values, 0.0))
    count = np.cumsum(finite)
    k = max(year, 3)
    with np.errstate(invalid="ignore", divide="ignore"):
        rules = {
            "persistence": values[t],
            "expanding_mean": total[t] / count[t],
            f"mean_{k}": np.array(
                [
                    np.mean(own)
                    if len(
                        own := values[max(0, i - k + 1) : i + 1][
                            np.isfinite(values[max(0, i - k + 1) : i + 1])
                        ]
                    )
                    else np.nan
                    for i in t
                ]
            ),
        }
    if seasonal:
        back = t - year + 1
        rules["seasonal_naive"] = np.where(back >= 0, values[np.clip(back, 0, None)], np.nan)
    if zero:
        rules["zero"] = np.zeros(len(t))
    return rules


@dataclass(frozen=True)
class Panel:
    id: str
    problem: Problem
    channels: tuple[Channel, ...]
    frequency: Frequency
    split: Split | StratifiedSplit
    sources: tuple[str, ...]
    excluded: Mapping[str, str] = field(default_factory=dict)
    """Entities left out, with the reason."""
    omitted_inputs: Mapping[str, str] = field(default_factory=dict)
    """Inputs the protocol names that this panel does not have, with the reason."""
    timing: tuple[str, ...] = ()
    """How publication lags were applied."""


MIN_TRAIN_YEARS = 3
"""A series needs this many years of training targets: each series is standardised on its own
training samples, so one with almost none cannot be scaled."""


@dataclass
class _Samples:
    series: Series
    windows: np.ndarray
    target: np.ndarray
    decision: np.ndarray
    month: np.ndarray
    basic: dict[str, np.ndarray]


def _samples(
    own: Series,
    n_channels: int,
    frequency: Frequency,
    *,
    seasonal: bool,
    zero: bool,
    label_lag: int = 0,
) -> _Samples | None:
    window, step, year = WINDOW[frequency], STEP[frequency], YEAR[frequency]
    if own.channels.shape != (len(own.periods), n_channels):
        raise DataError(f"{own.name}: channels do not match their names")
    if len(own.periods) > 1 and np.any(np.diff(own.periods).astype(int) != step):
        raise DataError(f"{own.name}: periods are not consecutive")
    finite_rows = np.isfinite(own.channels).all(axis=1)
    complete = np.convolve(finite_rows.astype(int), np.ones(window, dtype=int), "full")
    complete = complete[: len(finite_rows)] == window
    candidates = np.array(
        [
            i
            for i in range(window - 1, len(own.periods) - 1)
            if complete[i] and np.isfinite(own.target[i + 1]) and np.isfinite(own.target[i])
        ],
        dtype=int,
    )
    if not len(candidates):
        return None
    history = own.target
    if label_lag:
        history = np.full(len(own.target), np.nan)
        history[label_lag:] = own.target[: len(own.target) - label_lag]
    rules = basic_rules(history, candidates, year, seasonal=seasonal, zero=zero)
    ok = np.all([np.isfinite(r) for r in rules.values()], axis=0)
    t = candidates[ok]
    if not len(t):
        return None
    return _Samples(
        series=own,
        windows=np.stack([own.channels[i - window + 1 : i + 1] for i in t]),
        target=own.target[t + 1],
        decision=own.periods[t],
        month=own.periods[t + 1],
        basic={k: v[ok] for k, v in rules.items()},
    )


def assemble(
    *,
    panel_id: str,
    name: str,
    title: str,
    frequency: Frequency,
    series: Sequence[Series],
    channels: Sequence[Channel],
    target_channel: int | None,
    sources: Sequence[str],
    kind: Literal["classification", "regression"] = "regression",
    label_lag: int = 0,
    seasonal: bool = False,
    zero: bool = False,
    excluded: Mapping[str, str] | None = None,
    omitted_inputs: Mapping[str, str] | None = None,
    timing: Sequence[str] = (),
) -> Panel:
    """Windows ending at each period t with the target series' value at t + 1.

    A sample needs a complete window, a known target and every basic rule's forecast. Series
    with fewer than `MIN_TRAIN_YEARS` years of training targets are left out, and the split is
    recomputed until no more are left out.

    A classification panel's target series holds 0 and 1; its basic rules then read as the last
    outcome, the expanding base rate, the recent base rate and (with `zero`) "never".
    `label_lag` makes the basic rules read the target series as it was `label_lag` periods
    earlier, for a target that becomes known only that long after its period (NBER dates).
    """
    classification = kind == "classification"
    if classification:
        if target_channel is not None:
            raise DataError(f"{panel_id}: a classification has no target channel")
        for own in series:
            outcomes = own.target[np.isfinite(own.target)]
            if not np.isin(outcomes, (0.0, 1.0)).all():
                raise DataError(f"{panel_id}: {own.name} has a target other than 0 and 1")
    dropped = dict(excluded or {})
    kept: list[_Samples] = []
    for own in series:
        found = _samples(
            own, len(channels), frequency, seasonal=seasonal, zero=zero, label_lag=label_lag
        )
        if found is None:
            dropped[own.name] = "no complete window"
        else:
            kept.append(found)
    minimum = MIN_TRAIN_YEARS * YEAR[frequency]
    while True:
        if not kept:
            raise DataError(f"{panel_id}: no series left")
        split = split_dates(np.concatenate([k.month for k in kept]), gap=1)
        train_end = np.datetime64(split.train[1], "M")
        short = [k for k in kept if np.sum(k.month <= train_end) < minimum]
        if not short:
            break
        for k in short:
            dropped[k.series.name] = (
                f"fewer than {MIN_TRAIN_YEARS} years of training targets under the split"
            )
        kept = [k for k in kept if k not in short]
    target_month = np.concatenate([k.month for k in kept])
    rows = np.arange(len(target_month))
    val_start, val_end = (np.datetime64(d, "M") for d in split.validation)
    test_start = np.datetime64(split.test[0], "M")
    problem = Problem(
        name=name,
        title=title,
        track="N",
        kind=kind,
        channel_names=tuple(c.name for c in channels),
        scaled_channels=tuple(c.scaled for c in channels),
        windows=np.concatenate([k.windows for k in kept]),
        static=np.zeros((len(target_month), 0)),
        target=np.concatenate([k.target for k in kept]),
        series=np.concatenate([np.full(len(k.month), i) for i, k in enumerate(kept)]),
        series_names=tuple(k.series.name for k in kept),
        decision_month=np.concatenate([k.decision for k in kept]),
        target_month=target_month,
        train=rows[target_month <= train_end],
        validation=rows[(target_month >= val_start) & (target_month <= val_end)],
        test=rows[target_month >= test_start],
        basic={b: np.concatenate([k.basic[b] for k in kept]) for b in kept[0].basic},
        lookbacks=LOOKBACKS[frequency],
        values={}
        if classification
        else {i: (k.series.periods, k.series.target) for i, k in enumerate(kept)},
        target_channel=target_channel,
    )
    return Panel(
        id=panel_id,
        problem=problem,
        channels=tuple(channels),
        frequency=frequency,
        split=split,
        sources=tuple(sources),
        excluded=dropped,
        omitted_inputs=dict(omitted_inputs or {}),
        timing=tuple(timing),
    )


def r_only(panel: Panel) -> Problem:
    """The same samples with the theory-derived (E) channels removed: the TE ablation's input."""
    keep = [i for i, c in enumerate(panel.channels) if c.group == "R"]
    problem = panel.problem
    target_channel = problem.target_channel
    if target_channel is not None:
        target_channel = keep.index(target_channel)
    return replace(
        problem,
        name=f"{problem.name}__r_only",
        channel_names=tuple(problem.channel_names[i] for i in keep),
        scaled_channels=tuple(problem.scaled_channels[i] for i in keep),
        windows=problem.windows[:, :, keep],
        target_channel=target_channel,
    )


def lookahead(
    build: Callable[[Raw], Sequence[Series]],
    raw: Raw,
    cuts: Sequence[np.datetime64],
    frequency: Frequency,
    timing: Mapping[str, Timing],
) -> list[str]:
    """Rebuild from the raw data as published by the end of each cut period, and compare every
    row up to the cut with the full build.

    Returns the problems found (empty when none). A row that differs means a channel used a value
    published after its own forecast date.
    """
    full = {s.name: s for s in build(raw)}
    problems: list[str] = []
    for cut in cuts:
        end = cut.astype("datetime64[M]") + np.timedelta64(STEP[frequency] - 1, "M")
        for short in build(truncate(raw, end, timing)):
            whole = full.get(short.name)
            if whole is None:
                continue
            keep = short.periods <= cut
            position = np.searchsorted(whole.periods, short.periods[keep])
            inside = position < len(whole.periods)
            if not inside.all() or not np.array_equal(whole.periods[position], short.periods[keep]):
                problems.append(f"{short.name} at {cut}: periods differ")
                continue
            a, b = whole.channels[position], short.channels[keep]
            same = np.isclose(a, b, rtol=1e-9, atol=1e-9) | (np.isnan(a) & np.isnan(b))
            if not same.all():
                columns = sorted({int(c) for c in np.flatnonzero(~same.all(axis=0))})
                problems.append(f"{short.name} at {cut}: channels {columns} read later values")
    return problems


def fingerprint(problem: Problem) -> str:
    digest = hashlib.sha256()
    for array in (
        problem.windows,
        problem.target,
        problem.series,
        problem.decision_month.astype("datetime64[M]").astype(np.int64),
        problem.target_month.astype("datetime64[M]").astype(np.int64),
    ):
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def manifest(
    panel: Panel, lookahead_cuts: Sequence[str], digests: Mapping[str, str]
) -> dict[str, object]:
    """What is fixed before any model is fitted: no data value is written here, only dates,
    counts and digests."""
    problem = panel.problem
    counts = {
        "train": len(problem.train),
        "validation": len(problem.validation),
        "test": len(problem.test),
    }
    extra: dict[str, object] = {}
    if problem.kind == "classification":
        extra["kind"] = "classification"
        extra["training_positives"] = int(problem.target[problem.train].sum())
    return extra | {
        "panel": panel.id,
        "problem": problem.name,
        "title": problem.title,
        "protocol": PROTOCOL,
        "frequency": panel.frequency,
        "horizon_periods": 1,
        "window_periods": problem.max_lookback,
        "lookbacks": list(problem.lookbacks),
        "split": panel.split.as_dict(),
        "samples": counts,
        "missing_target_periods": {
            problem.series_names[i]: gaps
            for i, (_, v) in sorted(problem.values.items())
            if (gaps := inner_gaps(v))
        },
        "series": list(problem.series_names),
        "excluded": dict(sorted(panel.excluded.items())),
        "channels": [
            {"name": c.name, "group": c.group, "scaled": c.scaled, "definition": c.definition}
            for c in panel.channels
        ],
        "omitted_inputs": dict(sorted(panel.omitted_inputs.items())),
        "timing": list(panel.timing),
        "basic_rules": sorted(problem.basic),
        "target_channel": problem.target_channel,
        "sources": dict(sorted(digests.items())),
        "lookahead_check": {"cuts": list(lookahead_cuts), "problems": 0}
        if lookahead_cuts
        else {"cuts": [], "problems": 0, "note": "a cross-section has no time order to check"},
        "fingerprint_sha256": fingerprint(problem),
        "note": "Written before any model was fitted on this panel. Research evidence only.",
    }


def write_manifest(entry: Mapping[str, object], directory: Path = PANEL_MANIFESTS) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{entry['panel']}.json"
    path.write_text(json.dumps(entry, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return path
