"""Track T panels: raw files to the second arena's `Problem`, with theory-derived inputs.

Protocol: docs/model_selection/PROTOCOL_PANELS.md. `build(panel_id)` returns the panel and the raw
data it came from; `check_and_record` runs the look-ahead check and writes the panel's manifest
(split dates, counts, channel list, digests) before any model is fitted.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from prometheus.selection.panels import (
    accounts,
    allocation,
    core,
    credit,
    cycle,
    history,
    macro,
    markets,
    rates,
    risk,
    text,
)
from prometheus.selection.panels.core import Panel, Raw

BUILDERS = {
    **macro.BUILDERS,
    **markets.BUILDERS,
    **accounts.BUILDERS,
    **rates.BUILDERS,
    **cycle.BUILDERS,
    **history.BUILDERS,
    **credit.BUILDERS,
}
SERIES = {
    **macro.SERIES,
    **markets.SERIES,
    **accounts.SERIES,
    **rates.SERIES,
    **cycle.SERIES,
    **history.SERIES,
    **credit.SERIES,
}
TIMINGS = {
    **macro.TIMINGS,
    **markets.TIMINGS,
    **accounts.TIMINGS,
    **rates.TIMINGS,
    **cycle.TIMINGS,
    **history.TIMINGS,
    **credit.TIMINGS,
}


OTHERS: dict[str, Callable[..., dict[str, object]]] = {
    "T15": text.record,
    "T16": risk.record,
    "T17": allocation.record,
}
"""Tasks that are not window panels (text, daily quantiles, a decision layer): each records its
own manifest, `record(directory, write)`."""


def build(panel_id: str, data_dir: Path = core.DATA) -> tuple[Panel, Raw]:
    if panel_id not in BUILDERS:
        raise ValueError(f"unknown or not yet built panel {panel_id!r}")
    return BUILDERS[panel_id](data_dir)


def cut_dates(panel: Panel) -> list[np.datetime64]:
    """Where the look-ahead check cuts: the end of training, the end of validation, and the
    middle of training (none for a cross-section, which has no time order)."""
    if not isinstance(panel.split, core.Split):
        return []
    step = np.timedelta64(core.STEP[panel.frequency], "M")
    first = np.datetime64(panel.split.train[0], "M")
    train_end = np.datetime64(panel.split.train[1], "M") - step
    middle = first + (train_end - first) // 2
    middle = middle - (middle.astype(int) - first.astype(int)) % core.STEP[panel.frequency]
    return [middle, train_end, np.datetime64(panel.split.validation[1], "M") - step]


def check_and_record(
    panel: Panel, raw: Raw, directory: Path = core.PANEL_MANIFESTS, write: bool = True
) -> dict[str, object]:
    cuts = cut_dates(panel)
    problems = (
        core.lookahead(SERIES[panel.id], raw, cuts, panel.frequency, TIMINGS[panel.id])
        if cuts
        else []
    )
    if problems:
        raise core.DataError(f"{panel.id}: look-ahead check failed: {problems[:5]}")
    local = [s for s in panel.sources if "/" not in s]
    entry = core.manifest(panel, [str(c) for c in cuts], core.source_digests(local))
    if write:
        core.write_manifest(entry, directory)
    return entry


def build_all(ids: Sequence[str] | None = None, write: bool = True) -> list[dict[str, object]]:
    return [check_and_record(*build(i), write=write) for i in (ids or sorted(BUILDERS))]
