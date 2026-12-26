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
| [SNOOPING.md](SNOOPING.md) | Hansen's SPA over every Track L model against the basic rule, and the version 2 conclusions under blocks of 6, 12 and 24 months (robustness check; rules first in [SNOOPING_PROTOCOL.md](SNOOPING_PROTOCOL.md)) |
| [PROTOCOL_IMPROVEMENT.md](PROTOCOL_IMPROVEMENT.md) | combination, shrinkage and switching against the basic rule, tested on track T only (rules first, 2026-12-27) |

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
| 12. Robustness and stress | **partially validated**: walk-forward and training-size experiments exist; regime split of the champions done (exploratory, [REGIME_SPLIT.md](REGIME_SPLIT.md)); synthetic stress tests **deferred** (need refits) | `docs/arena_v2/RESULTS_AND_LIMITATIONS.md` |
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

## To-do list (updated 2026-12-19)

Done items keep their commit. Order matters where a step says "before".

**Model arena v2 and Track L**
- [x] Main study: 339 searches, 362 evaluations, statistics, report (af237b7); coverage gate repaired (e29d565)
- [x] Track L search finishes (2026-12-17 to 2026-12-26, 165 of 165 jobs, 128,700 trials)
- [x] Track L champions fixed from validation and committed **before** any Track L test prediction (aacc7ae, 2026-12-26) (code ready: `python -m prometheus.arena.v2.large_eval champions`, then commit, then `estimate`, `evaluate`, `report`; `evaluate` refuses to run before the commit)
- [x] Track L evaluation, hypotheses L1 to L9, tuning curves, report (951dc7a, 2026-12-26: 205 evaluations; after Holm none better or worse, L6 and L8 equivalent, seven inconclusive; tables T6/T7 and figure F12 in `docs/thesis/`, f80f817)
- [x] Commit `docs/arena_v2/manifests/selection_large/` once the search has finished (ca15344 and aacc7ae)
- [x] Desktop app page for the second arena (2026-12-26: the **Arena v2** page, `desktop/arena2.py` + `ui/pages/arena2.py`, reads champions, the Track L hypotheses once reported, the documents and figures from `docs/arena_v2/`; the catalogue's `model_arena` runner still runs the first arena)

**Task-specific model selection**
- [x] Protocol (98c50c3), task registry, trial index with backups, assignments version 1, router, monitor (beca5c4)
- [x] Assignments version 2 from Track L, with the same rules; matrix regenerated (3825f35, 43d45a2: n2_volatility lstm provisional; n3_return hybrid_tcn basic rule only; n1_inflation sarima basic rule only)
- [x] Model taxonomy: model × task × family table generated from the assignments ([MODEL_TAXONOMY.md](MODEL_TAXONOMY.md), `selection.taxonomy`, also written by `selection.documents`; 2026-12-26)
- [x] A dashboard page for the monitor; the first ECONOSIM module that asks the router for its model (2026-12-26: `desktop/selection.py`; the Arena v2 page shows the router's answer for every task, the taxonomy and the search monitor; the INFLATIONCAST, RECESSIONNET and Q-MACRO labs show the router's answer for their task, never substituting a model)
- [x] Regime split of the champions (2026-12-26, exploratory; rules first in [ROBUSTNESS_PROTOCOL.md](ROBUSTNESS_PROTOCOL.md) f920d61, results [REGIME_SPLIT.md](REGIME_SPLIT.md), `selection.robustness`)
- [x] Data snooping and block length (2026-12-27, robustness check raised by an external review; rules first b3f17e6, `selection.snooping`, [SNOOPING.md](SNOOPING.md)): N2 robust (SPA_c p < 0.0001; 46 of 53 models beat persistence, so persistence is a weak benchmark, not the LSTM a special model); N3 robust (nothing beats the mean; champion worse under every block); N1 borderline (SPA_c p 0.033 alone, 0.066 after Holm over the three problems; provisional with a 6-month block, basic rule only with 12 and 24). The written expectation for N1 (SPA_c above 0.05) was wrong
- [ ] Synthetic stress tests of the champions: deferred until after Track T (they need refits; the arena stores predictions, not fitted models)

**Track T: the 20 new task panels** ([PROTOCOL_PANELS.md](PROTOCOL_PANELS.md))
- [x] Dataset search: Kaggle (1,567 found, 25 shortlisted) and the open web ([DATASET_CANDIDATES.md](DATASET_CANDIDATES.md))
- [x] Protocol written before any download (2ac1a1a); economic theory as inputs, theory models and the TE ablation (50e667d)
- [x] Raw data downloaded and checksummed: 10 files, 32 MB (aad1863)
- [x] Laeven-Valencia Systemic Banking Crises Database 1970-2025: supplied by the owner, checksummed, Table A1 extracted to CSV (164 episodes) by `tools/extract_laeven_valencia.py`
- [x] Remaining sources downloaded 2026-12-19: OECD CPI and 3-month rates to 2020-12 (T04, T05), Census retail trade workbook (T14), IMF balance of payments, quarterly GDP and exchange rates (T19; data check passed, 64 countries with 15 years), Loughran-McDonald dictionary (T15, academic licence)
- [x] Panel builder (`prometheus.selection.panels`, `python -m prometheus.selection panels`): theory inputs computed one-sided, missing periods kept as gaps, look-ahead check by rebuilding from data as published at three cut dates, split dates, counts, channels and a fingerprint written to [manifests/panels/](manifests/panels/) **before** any model is fitted
- [x] First group built 2026-12-19: T01 PPI (15 series), T02 unemployment (21 countries), T03 GDP growth (25 countries), T12 liquidity
- [x] Second group built 2026-12-23, while the last two Track L jobs ran (one core, seconds): T04 exchange rates and T05 their volatility (21 currencies, Hong Kong dollar left out as a hard peg), T06 commodities (46 with every month 1960-2026), T14 retail sales (13 kinds, not adjusted), T19 capital flows (74 countries from 1995, net direct and portfolio, euro-area conversion); T01 rebuilt with its T06 commodity inputs (samples and split unchanged). Decisions in the protocol's amendment table
- [ ] Third group: ~~T07 rates, T08 policy~~ (built 2026-12-24, T08 as two binary panels), ~~T13 bank failures, T18 recessions~~ (built 2026-12-24); fourth: ~~T09 crises (JST R6 + Laeven-Valencia), T10 sovereign debt, T11 credit default~~ (built 2026-12-24, T09 also as T09_lv with the Laeven-Valencia labels); fifth: ~~T15 text, T16 VaR, T17 allocation~~ (built 2026-12-24: T15 as sentences with lexicon shares, T16 daily, T17 as a decision layer over N2/N3 forecasts; their models are still to write)
- [x] (2026-12-26, `selection/tsjobs.py`) Track T adapter for the econometric models: `Problem.values` may hold missing periods (US unemployment, October 2025), which the arena's AR/ARIMA code was not written for
- [ ] New model code the protocol needs: ~~text models (T15)~~ (written 2026-12-24, `selection/textmodels.py`), ~~count models (T13), quantile models (T16)~~ (written 2026-12-24), ~~the deep networks with Poisson and pinball losses~~ (written 2026-12-24 as `selection/deeptargets.py`, the arena unchanged), ~~the allocation layer (T17)~~ (written 2026-12-24, `panels/allocation.py`), ~~theory models (Phillips, Okun, UIP, Taylor, Schularick-Taylor logit, Markov switching)~~ (written 2026-12-24, `selection/theorymodels.py`)
- [x] Track T runner (`python -m prometheus.selection.trackt plan|run|status`): 856 jobs from the manifests, fingerprint check, test part removed, journals, at most 12 workers, refuses to start while Track L runs
- [ ] Searches for 19 panels, **after** Track L ends (January, after the laptop's rest) (plan: 922 jobs, incl. AR/ARIMA/ETS and the regime models of PROTOCOL_ATLAS 10.3/10.8, added 2026-12-26)
- [x] Atlas protocol written before any Track L or track T test prediction ([PROTOCOL_ATLAS.md](PROTOCOL_ATLAS.md)): entry format with tiers (champion, equivalent alternatives, worse, inconclusive), measured and interpretive reasons, task descriptors, cross-task hypotheses HX1-HX5, leave-one-task-out, forecast combination, regimes, a second horizon
- [x] Atlas protocol section 10 (2026-12-22, before any track T model was fitted): crisis atlas with stress champions, tail scores, named crisis episodes, design traits, one linear-skip transplant, conditional extensions C1-C4; the joint multi-scale model, graph SDE, router and iterative transplants are left until after the thesis
- [x] Design traits of 86 models (`atlas_traits.json`, read from each model's code; checked by `prometheus.selection.traits`), committed before any track T model was fitted
- [x] Markov-switching AR (`prometheus.selection.regimes`): EM with Hamilton filter and Kim smoother, BIC order on one sample, filtered stress probabilities and forecasts that use data up to t only, gaps not filled; tests recover known parameters and the true order
- [x] Regime-gated ridge and gradient boosting (`prometheus.selection.gated`): gate fitted on training periods only, causal, panel target pooled on its period grid with gaps kept; search ranges as the arena's ridge and gradient boosting
- [x] Tail scores (`prometheus.selection.tails`): shock-period loss, ES5, paired moving-block comparison
- [x] GARCH(1,1)-EVT (`prometheus.selection.evt`): Student-t GARCH by maximum likelihood, GPD tail of the residual losses, threshold 0.90 or 0.95 chosen on validation pinball loss; tests recover parameters and coverage on new data
- [x] Linear-skip transplant (`prometheus.selection.graft`, 2026-12-23): ridge on the flattened window with its penalty from 13 values chosen on validation, the deep model's searched settings refitted on the ridge residuals (arena code imported, not changed), three seeds, the ridge alone kept for the second comparison; donors are the two deep models with the lowest validation loss. Runs per panel after its search
- [ ] Section 10 extensions: C1a accounting-constrained neural drift on simulated banks; C1b on FDIC data (if a new 8-quarter window exists by 2027-02-28); C2 BIS cross-border network (data check written before download, by 2027-01-31); C3 copula VaR once T16 is built
- [x] Task descriptors computed from training parts, before any test prediction (2026-12-26, `prometheus.selection.descriptors`; written to `manifests/descriptors.json` beside the manifests, see the PROTOCOL_ATLAS amendment)
- [ ] Atlas entries, HX1-HX5, leave-one-task-out and the regime split, after every primary panel is evaluated
- [ ] Horizon 12 (stage B: N1, T01, T02, T03, T07; then stage C), **after** all horizon-1 evaluations and a cooling break of at least three days
- [ ] Champions committed, evaluation, TD/TH/TE hypotheses with Holm, assignments version 3 covering the new tasks
- [x] Improvement protocol written before any track T test prediction ([PROTOCOL_IMPROVEMENT.md](PROTOCOL_IMPROVEMENT.md), 2026-12-27): X1 HX4's combination against the basic rule, X2 shrinkage towards the basic rule, X3 a switch to the basic rule after turbulent periods; track T panels only, Holm over panels per candidate; the ideas came from the Track L results, so the Track L test months are never used to judge them
- [ ] Track T evaluation stores what PROTOCOL_IMPROVEMENT section 8 needs (per-seed validation and test predictions of the champion, the three best by validation and the basic rules; targets, series, scales, dates), then X1-X3 computed with `selection.improve`

**Schedule agreed with the owner (2026-12-20).** December: Track L finishes and is evaluated; the remaining track T
panels, task descriptors and new model code are built (light work, no searches). The machine then rests for at
least seven days with no heavy computation (only unit tests and editing; the full suite runs in CI), counted from
the end of the Track L evaluation. Track T
computation (horizon-1 searches and evaluations) starts in early January 2027; horizon 12 follows after its
cooling break (PROTOCOL_ATLAS.md section 8). Dates are a plan, not a rule: the order of the protocols decides.

**Between the end of the Track L search and the machine's rest (owner's choice, 2026-12-22).** In this order, all
light (one core, minutes; no searches):

1. Track L champions committed from validation, then the Track L evaluation (L1 to L9), assignments version 2,
   `selection_large/` committed, the new Track L figures.
2. ~~Panel group 2~~: done early, on 2026-12-23, while the last two Track L jobs were running.
3. ~~The linear-skip transplant~~: written and unit-tested on 2026-12-23, also early.

The seven days of rest start when these are done. Anything not finished moves to after the rest, never into it.

**Note on the roadmap.** [docs/ROADMAP.md](../ROADMAP.md) declares a feature freeze before 1.0 (no new model or
dataset unless it serves the confirmatory protocol or closes an integrity gap). Track T is new research for the thesis,
outside that freeze; it does not touch the confirmatory data, the frozen findings or the NO-GO status.
