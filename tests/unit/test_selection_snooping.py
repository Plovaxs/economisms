"""prometheus.selection.snooping on synthetic losses (SNOOPING_PROTOCOL.md)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from prometheus.selection import snooping

ROOT = Path(__file__).resolve().parents[2]


def test_stationary_indices_stay_in_range_and_follow_the_mean_block() -> None:
    rng = np.random.default_rng(0)
    index = snooping.stationary_indices(30, 5, 200, rng)
    assert index.shape == (200, 30)
    assert index.min() >= 0 and index.max() < 30
    # an endless block: every month follows the one before, wrapping round
    long = snooping.stationary_indices(30, 1e12, 50, rng)
    np.testing.assert_array_equal((long[:, 1:] - long[:, :-1]) % 30, 1)
    # a block of one month: the share of months that follow the previous one is about 1/30
    short = snooping.stationary_indices(30, 1, 400, rng)
    assert np.mean((short[:, 1:] - short[:, :-1]) % 30 == 1) < 0.1
    with pytest.raises(ValueError, match="mean block"):
        snooping.stationary_indices(30, 0.5, 2, rng)


def test_stationary_means_draw_the_same_months_for_every_column() -> None:
    rng = np.random.default_rng(1)
    column = rng.normal(size=80)
    values = np.column_stack([column, column, 2 * column])
    out = snooping.stationary_means(values, 6, 1200, np.random.default_rng(2))
    assert out.shape == (1200, 3)
    np.testing.assert_allclose(out[:, 0], out[:, 1])
    np.testing.assert_allclose(out[:, 2], 2 * out[:, 0])
    assert out[:, 0].mean() == pytest.approx(column.mean(), abs=0.05)


def _losses(n: int = 120, seed: int = 0) -> tuple[np.ndarray, np.random.Generator]:
    rng = np.random.default_rng(seed)
    return 1.0 + rng.random(n), rng


def test_spa_finds_a_clearly_better_model() -> None:
    basic, rng = _losses()
    noise = [basic + rng.normal(0.0, 0.3, len(basic)) for _ in range(5)]
    good = 0.6 * basic
    models = np.column_stack([*noise, good])
    names = [f"noise{i}" for i in range(5)] + ["good"]
    out = snooping.spa(basic, models, names, resamples=2000)
    assert out["best_model"] == "good"
    assert out["best_relative_difference"] == pytest.approx(-0.4)
    assert out["p_consistent"] < 0.01
    assert out["p_lower"] <= out["p_consistent"] <= out["p_upper"]
    assert out["models"] == out["models_used"] == 6


def test_spa_finds_nothing_when_every_model_is_worse() -> None:
    basic, rng = _losses(seed=1)
    models = np.column_stack([basic + 0.5 + rng.random(len(basic)) for _ in range(4)])
    out = snooping.spa(basic, models, list("abcd"), resamples=1000)
    assert out["statistic"] == 0.0
    assert out["p_consistent"] == out["p_lower"] == out["p_upper"] == 1.0


def test_spa_allows_for_the_search_over_many_models() -> None:
    """Fifty models no better than the rule: the best raw comparison may look good, SPA does not."""
    basic, rng = _losses(n=150, seed=3)
    models = np.column_stack([basic + rng.normal(0.0, 0.4, len(basic)) for _ in range(50)])
    names = [f"m{i}" for i in range(50)]
    out = snooping.spa(basic, models, names, resamples=2000)
    assert out["p_consistent"] > 0.05
    assert out["p_upper"] >= out["p_consistent"]


def test_spa_leaves_out_models_identical_to_the_rule() -> None:
    basic, _ = _losses(seed=2)
    same = np.column_stack([basic, basic])
    out = snooping.spa(basic, same, ["x", "y"], resamples=200)
    assert out["models_used"] == 0 and "best_model" not in out
    assert out["p_consistent"] == 1.0
    mixed = np.column_stack([basic, 0.5 * basic])
    found = snooping.spa(basic, mixed, ["same", "half"], resamples=500)
    assert found["models_used"] == 1 and found["best_model"] == "half"
    with pytest.raises(ValueError, match="three months"):
        snooping.spa(basic[:2], same[:2], ["x", "y"])
    with pytest.raises(ValueError, match="names"):
        snooping.spa(basic, same, ["x"])


def _problem(seed: int, champion_scale: float) -> dict[str, np.ndarray]:
    basic, rng = _losses(n=96, seed=seed)
    return {
        "rule": basic,
        "champ": champion_scale * basic,
        "bad": basic + 0.8,
        "noise": basic + rng.normal(0.0, 0.6, len(basic)),
    }


def _detail(found: dict[str, Any]) -> list[dict[str, Any]]:
    """A version 2 record made from block 12, plus one exploratory problem with a recorded p."""
    detail: list[dict[str, Any]] = []
    for problem, track in (("pa", "N"), ("pb", "N")):
        p_values = found["12"][problem]["p_values"]
        detail.append(
            {
                "problem": problem,
                "track": track,
                "basic_rule": "rule",
                "champion": "champ",
                "against_basic_rule": {k: {"p_value": v} for k, v in p_values.items()},
            }
        )
    detail.append(
        {
            "problem": "ex",
            "track": "E",
            "basic_rule": "r",
            "champion": "c",
            "against_basic_rule": {"c": {"p_value": 0.001}},
        }
    )
    detail.append(
        {
            "problem": "plain",
            "track": "E",
            "basic_rule": "r",
            "champion": "r",
            "against_basic_rule": {},
        }
    )
    return detail


def _found() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    monthly = {"pa": _problem(0, 0.5), "pb": _problem(1, 1.0)}
    skeleton = [
        {"problem": p, "track": "N", "basic_rule": "rule", "champion": "champ"} for p in monthly
    ] + [
        {"problem": "ex", "track": "E", "basic_rule": "r", "champion": "c",
         "against_basic_rule": {"c": {"p_value": 0.001}}},
        {"problem": "plain", "track": "E", "basic_rule": "r", "champion": "r"},
    ]  # fmt: skip
    found = snooping.sensitivity(monthly, skeleton, resamples=1000)
    return found, _detail(found)


def test_block_sensitivity_decides_per_block_and_reproduces_block_12() -> None:
    found, detail = _found()
    assert set(found) == {"12", "6", "24"}
    for block in found.values():
        pa, pb = block["pa"], block["pb"]
        assert pa["champion"]["decision"] == "better"
        assert pa["champion"]["status"] == "provisional"
        assert pb["champion"]["decision"] == "equivalent"
        assert pb["champion"]["status"] == "basic_rule_only"
        assert "bad" in pa["rejected"] and "bad" in pb["rejected"]
        assert pa["champion"]["holm_p_over_problems"] >= pa["champion"]["p_value"]
    snooping.check_reproduces(found, detail)
    moved = copy.deepcopy(detail)
    moved[0]["against_basic_rule"]["champ"]["p_value"] += 0.01
    with pytest.raises(ValueError, match="does not reproduce"):
        snooping.check_reproduces(found, moved)
    missing = copy.deepcopy(detail)
    del missing[1]["against_basic_rule"]["noise"]
    with pytest.raises(ValueError, match="does not reproduce"):
        snooping.check_reproduces(found, missing)


def test_a_champion_that_is_the_basic_rule_gets_no_comparison() -> None:
    monthly = {"pa": _problem(4, 0.7)}
    skeleton = [{"problem": "pa", "track": "N", "basic_rule": "rule", "champion": "rule"}]
    found = snooping.sensitivity(monthly, skeleton, resamples=300)
    assert found["12"]["pa"]["champion"] is None


def _result() -> dict[str, Any]:
    found, _ = _found()
    basic, rng = _losses(seed=5)
    models = np.column_stack([0.7 * basic, basic + rng.random(len(basic))])
    spa = {
        str(b): snooping.spa(basic, models, ["m", "n"], mean_block=b, resamples=300)
        for b in snooping.MEAN_BLOCKS
    }
    same = {
        str(b): snooping.spa(basic, np.column_stack([basic]), ["s"], mean_block=b, resamples=50)
        for b in snooping.MEAN_BLOCKS
    }
    found = {b: {"n1_inflation": v["pa"], "n3_return": v["pb"]} for b, v in found.items()}
    found = json.loads(json.dumps(found))
    found["12"]["n3_return"]["champion"] = None
    return {
        "rules": "docs/model_selection/SNOOPING_PROTOCOL.md",
        "spa": {
            "n1_inflation": {
                "basic_rule": "rule",
                "test_months": len(basic),
                "spa": spa,
                "spa_consistent_holm_over_problems": 0.002,
            },
            "n3_return": {
                "basic_rule": "rule",
                "test_months": len(basic),
                "spa": same,
                "spa_consistent_holm_over_problems": 1.0,
            },
        },
        "block_sensitivity": found,
    }


def test_render_and_main_write_the_tables_in_a_fixed_order(tmp_path: Path) -> None:
    result = _result()
    text = snooping.render(result)
    assert text.index("| n1_inflation | `rule` | 2 | 6 |") < text.index(
        "| n1_inflation | `rule` | 2 | 12 |"
    )
    assert "| n3_return | `rule` | 0 | 12 | 1.0000 |" in text
    assert "champion is the basic rule" in text
    assert "`bad`" in text
    assert snooping.main(tmp_path, result) == 0
    written = json.loads((tmp_path / "results" / "snooping.json").read_text(encoding="utf-8"))
    # the document does not depend on the key order the JSON file was written with
    assert snooping.render(written) == (tmp_path / "SNOOPING.md").read_text(encoding="utf-8")
    assert snooping._p(3e-6) == "3.0e-06"


def test_the_committed_document_matches_its_result() -> None:
    folder = ROOT / "docs" / "model_selection"
    result = json.loads((folder / "results" / "snooping.json").read_text(encoding="utf-8"))
    assert snooping.render(result) == (folder / "SNOOPING.md").read_text(encoding="utf-8")
    assert result["robustness_check_of_seen_test_data"] is True
