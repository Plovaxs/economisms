"""The atlas's design-trait table (PROTOCOL_ATLAS.md section 10.4): complete and well formed."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from prometheus.arena.v2 import classical, econometric, models, networks
from prometheus.selection import traits


def _arena_models() -> tuple[str, ...]:
    return (
        *classical.MODELS,
        *networks.DEEP,
        *networks.HYBRIDS,
        *models.QUANTUM,
        *models.COMPRESSED,
        *econometric.GARCH,
        "ets",
        "ar",
        "arima",
        "sarima",
        "arimax",
        "var",
        "har_rv",
        "logit",
        "probit",
    )


def test_every_arena_model_has_an_entry_with_its_family() -> None:
    table = traits.load()
    assert traits.uncovered(_arena_models(), table) == []
    for name in _arena_models():
        assert table[name].family == models.family(name), name
        assert not table[name].planned, name


def test_the_recorded_table_is_well_formed() -> None:
    table = traits.load()
    assert len(table) > 80
    for name, entry in table.items():
        assert entry.reason, name
        if entry.traits is None:
            assert entry.planned
    # planned models named by the protocols are present
    for name in ("ms_ar", "regime_gated_ridge", "regime_gated_gbm", "garch_evt"):
        assert table[name].planned


def test_traits_follow_the_code() -> None:
    table = traits.load()
    assert traits.has(table, "ridge", "linear_path")
    assert traits.has(table, "res_mlp", "linear_path")
    assert not traits.has(table, "transformer", "linear_path")
    assert not traits.has(table, "tcn", "linear_path")
    assert traits.has(table, "nhits", "multiscale")
    assert not traits.has(table, "nbeats", "multiscale")
    assert traits.has(table, "patchtst", "multiscale")
    assert traits.has(table, "ssm_selective", "state_space")
    assert not traits.has(table, "ssm_selective", "regime_gate")
    assert traits.has(table, "ms_ar", "regime_gate")
    assert traits.has(table, "quantum_kernel", "kernel")
    # the hybrids carry their encoder's traits
    for hybrid in networks.HYBRIDS:
        base = table[hybrid.removeprefix("hybrid_")].traits
        assert table[hybrid].traits == base, hybrid


def test_has_refuses_basic_rules_open_entries_and_unknown_traits() -> None:
    table = traits.load()
    with pytest.raises(traits.TraitError, match="basic rule"):
        traits.has(table, "persistence", "linear_path")
    with pytest.raises(traits.TraitError, match="no traits yet"):
        traits.has(table, "text_hybrid", "attention")
    with pytest.raises(traits.TraitError, match="unknown trait"):
        traits.has(table, "ridge", "wavelet")


def _write(tmp_path: Path, models_part: Any, definitions: Any = None) -> Path:
    raw = json.loads(traits.TABLE.read_text(encoding="utf-8"))
    raw["models"] = models_part
    if definitions is not None:
        raw["traits"] = definitions
    path = tmp_path / "t.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


def _model(**change: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {"family": "ml", "traits": ["kernel"], "reason": "r", "planned": False}
    entry.update(change)
    return entry


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ({"family": "ml"}, "exactly"),
        (_model(family="magic"), "unknown family"),
        (_model(reason=" "), "no reason"),
        (_model(planned="no"), "planned must"),
        (_model(traits=None), "only a planned"),
        (_model(traits="kernel"), "list without repeats"),
        (_model(traits=["kernel", "kernel"]), "list without repeats"),
        (_model(traits=["wavelet"]), "unknown traits"),
        (_model(family="basic"), "basic rule has no"),
    ],
)
def test_bad_entries_are_refused(tmp_path: Path, entry: dict[str, Any], message: str) -> None:
    with pytest.raises(traits.TraitError, match=message):
        traits.load(_write(tmp_path, {"m": entry}))


def test_bad_tables_are_refused(tmp_path: Path) -> None:
    with pytest.raises(traits.TraitError, match="no models"):
        traits.load(_write(tmp_path, {}))
    with pytest.raises(traits.TraitError, match="exactly the traits"):
        traits.load(_write(tmp_path, {"m": _model()}, {"kernel": "k"}))
    planned_open = _model(traits=None, planned=True)
    assert traits.load(_write(tmp_path, {"m": planned_open}))["m"].traits is None
