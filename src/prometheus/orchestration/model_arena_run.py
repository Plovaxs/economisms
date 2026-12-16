"""The `model_arena` job: classical, deep, quantum and hybrid models on the same four problems.

Offline: reads only committed snapshots. The protocol (tasks, splits, models, decision rule) is
`docs/MODEL_ARENA_PROTOCOL.md`; this module runs it and writes the result as a sealed artifact.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import torch

from prometheus.arena.compare import BETTER, WORSE, evaluate_task
from prometheus.arena.models import FAMILY_LABELS
from prometheus.arena.tasks import DATA_DIR, TASK_BUILDERS
from prometheus.evidence.contracts import CONVENTIONS
from prometheus.evidence.export import build_evidence_bundle
from prometheus.evidence.repository_status import current_repository_gate_report
from prometheus.experiments.manifest import (
    RunManifest,
    compute_result_hash,
    new_run_id,
    now_iso,
)

MAX_SEEDS = 10

LIMITATIONS = (
    "Exploratory: earlier studies in this repository have already read these test periods.",
    "Latest revisions of the data, not what a forecaster saw at the time (the recession inputs "
    "apply fixed publication lags).",
    "One chronological split per task; models are not refitted as the test period advances.",
    "Quantum models are simulated exactly, without noise, on four qubits. Nothing here is a "
    "claim about quantum hardware or about larger circuits.",
    "Small networks with a small, equal tuning budget: a much larger search could change a "
    "result, for any family.",
    "The recession test period has few recession months, so its intervals are wide.",
)


@dataclass(frozen=True, slots=True)
class ModelArenaRunConfig:
    seed: int = 0
    tasks: tuple[str, ...] = ("recession", "inflation", "volatility", "market_return")
    n_seeds: int = 3
    max_epochs: int = 300
    patience: int = 30
    bootstrap_resamples: int = 5_000

    def __post_init__(self) -> None:
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        if not self.tasks or len(set(self.tasks)) != len(self.tasks):
            raise ValueError("tasks must be a non-empty list without repeats")
        unknown = [name for name in self.tasks if name not in TASK_BUILDERS]
        if unknown:
            raise ValueError(f"unknown task(s) {unknown}; choose from {sorted(TASK_BUILDERS)}")
        if not 1 <= self.n_seeds <= MAX_SEEDS:
            raise ValueError(f"n_seeds must be between 1 and {MAX_SEEDS}")
        if self.max_epochs < 1:
            raise ValueError("max_epochs must be a positive integer")
        if self.patience < 1:
            raise ValueError("patience must be a positive integer")
        if self.bootstrap_resamples < 100:
            raise ValueError("bootstrap_resamples must be at least 100")

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ModelArenaRunConfig:
        if set(payload) != {item.name for item in fields(cls)}:
            raise ValueError(
                "model_arena recipe requires exactly the complete configuration fields"
            )
        values = dict(payload)
        try:
            if not isinstance(values["tasks"], (list, tuple)):
                raise ValueError("tasks must be a list of task names")
            values["tasks"] = tuple(values["tasks"])
            return cls(**values)
        except TypeError as exc:
            raise ValueError(f"invalid model_arena recipe: {exc}") from exc


@dataclass(frozen=True, slots=True)
class ModelArenaJobResult:
    payload: dict[str, Any]
    manifest: RunManifest
    evidence_bundle: dict[str, Any]


def summarise(tasks: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """The headline: for each family, its validation-chosen model on each task."""
    scoreboard: dict[str, dict[str, float]] = {}
    verdicts: dict[str, dict[str, str]] = {}
    tally = {BETTER: 0, WORSE: 0}
    compared = 0
    for name, task in tasks.items():
        for family, key in task["family_best"].items():
            label = FAMILY_LABELS[family]
            row = task["models"][key]
            scoreboard.setdefault(label, {})[name] = row["skill_vs_naive"]
            verdicts.setdefault(label, {})[name] = row["verdict"]
            if family != "classical":
                compared += 1
                tally[row["verdict"]] = tally.get(row["verdict"], 0) + 1
    answer = (
        f"Of {compared} comparisons of a deep, quantum or hybrid model with the best classical "
        f"model, {tally[BETTER]} were better, {tally[WORSE]} worse and "
        f"{compared - tally[BETTER] - tally[WORSE]} showed no detectable difference."
    )
    # The same numbers as flat rows: what a table (the desktop window's, or a spreadsheet) reads.
    every_model = [
        {
            "task": name,
            "model": row["label"],
            "family": FAMILY_LABELS[row["family"]],
            "role": row["role"],
            "test_loss": row["test_loss"],
            "skill_vs_naive": row["skill_vs_naive"],
            "verdict": row["verdict"],
            "n_parameters": row["n_parameters"],
        }
        for name, task in tasks.items()
        for row in task["models"].values()
    ]
    quantum_part = [
        {
            "task": name,
            "model": task["models"][pair["model"]]["label"],
            "control": task["models"][pair["control"]]["label"],
            "difference": pair["difference"],
            "ci_low": pair["ci_low"],
            "ci_high": pair["ci_high"],
            "verdict": pair["verdict"],
        }
        for name, task in tasks.items()
        for pair in task["quantum_part"]
    ]
    return {
        "verdict": f"{tally[BETTER]} of {compared} advanced-model comparisons beat classical",
        "answer": answer,
        "skill_vs_naive_by_family": scoreboard,
        "verdict_by_family": verdicts,
        "every_model": every_model,
        "does_the_quantum_part_help": quantum_part,
    }


def run_model_arena(
    config: ModelArenaRunConfig, *, data_dir: Path = DATA_DIR
) -> ModelArenaJobResult:
    threads = torch.get_num_threads()
    # Tiny networks: one thread is faster than many, and repeats give the same numbers.
    torch.set_num_threads(1)
    try:
        tasks = {
            name: evaluate_task(
                TASK_BUILDERS[name](data_dir),
                seed=config.seed,
                n_seeds=config.n_seeds,
                max_epochs=config.max_epochs,
                patience=config.patience,
                resamples=config.bootstrap_resamples,
            )
            for name in config.tasks
        }
    finally:
        torch.set_num_threads(threads)
    recorded = json.loads(json.dumps(asdict(config)))
    payload: dict[str, Any] = {
        "schema_version": 1,
        "accounting_convention": CONVENTIONS["model_arena"],
        "config": recorded,
        **summarise(tasks),
        "tasks": tasks,
        "limitations": list(LIMITATIONS),
    }
    manifest = RunManifest(
        new_run_id("pmth-model-arena"),
        now_iso(),
        config.seed,
        recorded,
        compute_result_hash(payload),
    )
    bundle = build_evidence_bundle(manifest, [], current_repository_gate_report())
    bundle["model_arena"] = payload
    return ModelArenaJobResult(payload=payload, manifest=manifest, evidence_bundle=bundle)


def main(argv: Sequence[str] | None = None) -> int:
    default = ModelArenaRunConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", default=list(default.tasks))
    parser.add_argument("--seed", type=int, default=default.seed)
    parser.add_argument("--n-seeds", type=int, default=default.n_seeds)
    parser.add_argument("--max-epochs", type=int, default=default.max_epochs)
    parser.add_argument("--patience", type=int, default=default.patience)
    parser.add_argument("--bootstrap-resamples", type=int, default=default.bootstrap_resamples)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        config = ModelArenaRunConfig(
            seed=args.seed,
            tasks=tuple(args.tasks),
            n_seeds=args.n_seeds,
            max_epochs=args.max_epochs,
            patience=args.patience,
            bootstrap_resamples=args.bootstrap_resamples,
        )
    except ValueError as exc:
        parser.error(str(exc))
    result = run_model_arena(config)
    text = json.dumps(result.payload, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
