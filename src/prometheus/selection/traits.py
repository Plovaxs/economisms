"""Design traits of every model, for the atlas's "which design property wins" analysis.

The table lives in `docs/model_selection/atlas_traits.json` (PROTOCOL_ATLAS.md section 10.4) and is
fixed before any track T test prediction. This module reads and checks it; it never changes it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
TABLE = ROOT / "docs" / "model_selection" / "atlas_traits.json"

TRAITS = (
    "linear_path",
    "multiscale",
    "state_space",
    "recurrent",
    "attention",
    "convolution",
    "tree_ensemble",
    "regime_gate",
    "kernel",
)
"""The traits of section 10.4, in its order. No trait is added after test results exist."""

FAMILIES = frozenset({"basic", "econometric", "ml", "compressed", "deep", "hybrid", "quantum"})
LEARNED = FAMILIES - {"basic"}


class TraitError(ValueError):
    pass


@dataclass(frozen=True)
class Entry:
    family: str
    traits: frozenset[str] | None
    """None only for a planned model whose design is not yet written."""
    reason: str
    planned: bool


def _entry(name: str, raw: Any) -> Entry:
    if not isinstance(raw, dict) or set(raw) != {"family", "traits", "reason", "planned"}:
        raise TraitError(f"{name}: an entry needs exactly family, traits, reason and planned")
    family, traits, reason, planned = raw["family"], raw["traits"], raw["reason"], raw["planned"]
    if family not in FAMILIES:
        raise TraitError(f"{name}: unknown family {family!r}")
    if not isinstance(reason, str) or not reason.strip():
        raise TraitError(f"{name}: no reason")
    if not isinstance(planned, bool):
        raise TraitError(f"{name}: planned must be true or false")
    if traits is None:
        if not planned:
            raise TraitError(f"{name}: only a planned model may leave its traits open")
        return Entry(family, None, reason, planned)
    if not isinstance(traits, list) or len(set(traits)) != len(traits):
        raise TraitError(f"{name}: traits must be a list without repeats")
    unknown = set(traits) - set(TRAITS)
    if unknown:
        raise TraitError(f"{name}: unknown traits {sorted(unknown)}")
    if family == "basic" and traits:
        raise TraitError(f"{name}: a basic rule has no design traits")
    return Entry(family, frozenset(traits), reason, planned)


def load(path: Path = TABLE) -> dict[str, Entry]:
    """The checked table: model name to its entry."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if set(raw.get("traits", {})) != set(TRAITS):
        raise TraitError("the trait definitions must be exactly the traits of section 10.4")
    models = raw.get("models")
    if not isinstance(models, dict) or not models:
        raise TraitError("no models")
    return {name: _entry(name, value) for name, value in models.items()}


def names(path: Path = TABLE) -> dict[str, dict[str, str]]:
    """Panel -> (code name -> table entry), for code names that differ from the table's."""
    raw = json.loads(path.read_text(encoding="utf-8")).get("names", {})
    panels = raw.get("panels", {}) if isinstance(raw, dict) else {}
    if not isinstance(panels, dict) or not all(
        isinstance(m, dict) and all(isinstance(v, str) for v in m.values()) for m in panels.values()
    ):
        raise TraitError("names.panels must map each panel to code name -> entry name")
    return {str(p): dict(m) for p, m in panels.items()}


def resolve(panel: str, model: str, mapping: dict[str, dict[str, str]]) -> str:
    """The table entry a model of a panel is read from: its mapped name, else its own."""
    return mapping.get(panel, {}).get(model, model)


def uncovered(names: tuple[str, ...] | list[str], table: dict[str, Entry]) -> list[str]:
    """Models that have no entry, in the order given."""
    return [n for n in names if n not in table]


def has(table: dict[str, Entry], name: str, trait: str) -> bool:
    """Whether a learned model has a trait; an open (planned) entry may not be asked."""
    if trait not in TRAITS:
        raise TraitError(f"unknown trait {trait!r}")
    entry = table[name]
    if entry.family not in LEARNED:
        raise TraitError(f"{name} is a basic rule and is not part of the trait analysis")
    if entry.traits is None:
        raise TraitError(
            f"{name} has no traits yet; they must be fixed before its test predictions"
        )
    return trait in entry.traits
