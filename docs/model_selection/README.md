# Task-specific model selection

Research evidence only. Nothing here is a forecasting product or investment advice, and the repository's
research-only NO-GO status is unchanged. No model is approved for use.

This answers the request to choose a model per economic task from evidence, not to assume one family is best.
It is built on the second model arena (`docs/arena_v2/`) and does not re-run any of it.

| File | What it is |
|---|---|
| [PROTOCOL.md](PROTOCOL.md) | the rules, committed before the matrix was computed (98c50c3) |
| [ASSIGNMENT_MATRIX.md](ASSIGNMENT_MATRIX.md) | the task-to-model matrix, generated from the records |
| [assignments.json](assignments.json) | the versioned manifest the router reads (active version, history) |
| [results/assignment_v1.json](results/assignment_v1.json) | every number behind version 1: each model against the basic rule, rankings, Pareto fronts, weight sensitivity |
| [COMPARATIVE_ANALYSIS.md](COMPARATIVE_ANALYSIS.md) | the twelve questions of the request, answered from this evidence |
| [FAULT_TOLERANCE.md](FAULT_TOLERANCE.md) | what protects the running experiments, what was added, and what was not done |

Code: `src/prometheus/selection/` (`tasks`, `registry`, `assign`, `router`, `monitor`, `documents`).
Commands: `python -m prometheus.selection {registry,assign,status,route,matrix}`.
Tests: `tests/unit/test_model_selection.py` (30 tests).

## Result in one paragraph

Of the 24 tasks named in the request, **4 are benchmarked** here (inflation, recession, stock-market excess
return, volatility), 12 have related evidence from earlier studies that is not a comparable benchmark, and 8 have
no data or study in this repository. Of the seven benchmarked panels, **only volatility has an assignment that
passes the rules**: the GRU, chosen on validation, beats the persistence rule on the test window (loss 26.5%
lower, Holm p 0.0003, status `provisional`). On the exploratory problems the TFT (US inflation) and the BiGRU (S&P
500 volatility) beat their basic rules, status `experimental`. For N1 inflation (SARIMA, 34% lower loss than the
seasonal naive rule, raw p 0.025, Holm p 0.075), the recession problem, and both excess-return problems, no
model was shown to beat the basic rule, and the router says so instead of returning a model. On N3 the
validation champion is significantly **worse** than the historical mean.

## Status of each part of the request

Statuses as the request defines them: implemented, tested, empirically validated, partially validated, pending
execution, failed, not applicable. "Tested" means unit tests in this repository; "validated" means checked on the
real records.

| Request section | Status | Evidence |
|---|---|---|
| 2. Preserve infrastructure, do not disturb running experiments | **implemented**: nothing in the running Track L code was edited; its journals and the evaluation files were backed up with SHA-256 checksums (1,080 files, `ECONS_backups/arena_v2_work-20261219T0110/`, outside the repository) | [FAULT_TOLERANCE.md](FAULT_TOLERANCE.md) |
| 3. Heterogeneous model families | **validated** (existing): 6 basic, 12 econometric, 11 ML, 3 compressed, 22 deep, 6 hybrid, 2 quantum-only in the second arena; simulated circuits only | `docs/arena_v2/MODEL_ARCHITECTURES.md` |
| 4. Task registry, each task its own selection problem | **implemented, tested**; 4 of 24 tasks benchmarked, the rest marked with reasons | `selection/tasks.py`, matrix section 1 |
| 5. Large-scale benchmarking, provenance per trial | **validated** for the arena: every trial journal carries data hash, library versions, seed and limits; the registry indexes 8,640 track B trials, Track L trials so far, and 3,723 evaluation runs. Git commit, CPU/RAM per trial are not in the journals | `selection/registry.py` |
| 6. Fault tolerance and safety nets | **partially implemented**: trial-level resume, atomic writes and failure isolation existed; registry, checked backups and a stale-job monitor added; epoch-level checkpoints, leases and automatic suspension **not done** (would mean editing the running search) | [FAULT_TOLERANCE.md](FAULT_TOLERANCE.md) |
| 7. Metrics per task | **validated** (existing): MAE, RMSE, MASE, bias, R², CRPS, coverage; F1, recall, MCC, ROC-AUC, Brier for recession; costs. Financial metrics (Sharpe, drawdown) **not applicable** to these forecasts | `docs/arena_v2/results/` |
| 8. Leakage-safe validation and statistics | **validated** (existing): chronological splits, training-only scaling, walk-forward; block bootstrap, Diebold-Mariano, Holm; vintage data **blocked** (FRED/ALFRED unreachable) | `docs/arena_v2/STATISTICAL_ANALYSIS.md` |
| 9. Multi-objective ranking, Pareto, weight sensitivity | **implemented, tested, computed** (descriptive; uses test losses, never changes a champion) | matrix section 4 |
| 10. Assignment matrix from records | **implemented, tested, computed** (version 1); champions are validation minima, checked by a test | [ASSIGNMENT_MATRIX.md](ASSIGNMENT_MATRIX.md) |
| 11. Registry and routing, promotion, rollback, no silent fallback | **implemented, tested**; no ECONOSIM module calls the router yet | `selection/router.py` |
| 12. Robustness and stress | **partially validated**: walk-forward and training-size experiments exist; regime-split and synthetic stress tests of the champions **pending** | `docs/arena_v2/RESULTS_AND_LIMITATIONS.md` |
| 13. Monitoring | **implemented, tested** as a command (`status`), with the remaining time labelled an estimate; no dashboard page yet | `selection/monitor.py` |
| 14. Comparative analysis | **partially validated**: answered from the main study; Track L will add version 2 | [COMPARATIVE_ANALYSIS.md](COMPARATIVE_ANALYSIS.md) |
| 15. Artifacts | matrix, manifest, detail JSON, SQLite registry and backups, protocol, reports; Parquet not used | this directory |
| 16. Verification | 30 unit tests, including failure injection (a cut-short journal line, a failed import leaving no partial rows, a rolled-back transaction, a damaged backup detected) | `tests/unit/test_model_selection.py` |
| 17. Phases 3-8 | Phase 3 (Track L) **running**, about 31% of its planned work done on 2026-12-19; Phase 6 integration into modules **pending** | `python -m prometheus.selection status` |

## How to resume

1. Let the Track L search finish (`uv run --no-sync python -m prometheus.arena.v2.large_cli search --workers 14`
   resumes from its journals if it stops). Check progress with `python -m prometheus.selection status`.
2. Rebuild the index and back it up: `python -m prometheus.selection registry --backup`.
3. Evaluate Track L (champions fixed from validation and committed before any Track L test prediction; protocol
   section 9 of `docs/arena_v2/PROTOCOL.md`), then add version 2 of the assignments with the same rules and
   regenerate the matrix (`python -m prometheus.selection.documents`).
