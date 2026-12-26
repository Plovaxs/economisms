# Figures and tables planned for the thesis (draft)

Each item names the result file it will be drawn from. Figures are generated from result files,
never by hand.

**Drawn so far (2026-12-26), the items that need no test result:** F1, F3 and F4 in
`docs/thesis/figures/`; T1, T2, the source table of F2 and the Track L search part of T5 in
`docs/thesis/TABLES.md`. All come from `python -m prometheus.selection.thesisfigures`, which reads
panel manifests, the Track T plan and the Track L selection files (validation losses only). The rest
waits for Track T (F5-F11) and the confirmatory write-up (T4).

**Drawn after the Track L evaluation (2026-12-26):** T3 (both versions of the assignments), F12 and
T6 (L1-L9) and T7 (what 300 search draws changed on the test period against 30), in
`docs/thesis/RESULTS_TABLES.md` and `docs/thesis/figures/f12_track_l_hypotheses.png`, from
`python -m prometheus.selection.thesisresults`, which reads only committed result files.

| # | Figure or table | Chapter | Source (when it exists) |
|---|---|---|---|
| F1 | The three evidence layers and their protocols (flowchart) | Methodology 1 | protocols; no result needed |
| F2 | Timing of information: decision date, publication lags, target date | Methodology 3 | panel manifests (`timing`) |
| F3 | The split of every panel on one time axis (train, validation, test) | Methodology 3 | `docs/model_selection/manifests/panels/*.json` |
| T1 | Panels: target, frequency, series, samples per part, sources | Methodology 2-3 | panel manifests |
| T2 | Model families and how many models each panel can read | Methodology 4 | model registry, panel manifests (`excluded`) |
| F4 | Validation loss against search draws (Track L: 30 vs 300 vs 3,000) | Results | `docs/arena_v2/manifests/selection_large*/` |
| T3 | Champion per problem, first and second version of the assignments | Results | `docs/model_selection/assignments.json` (v1, v2) |
| F12, T6 | Track L hypotheses L1-L9: relative difference, 90% interval, decision after Holm | Results | `docs/arena_v2/results/large_results.json` |
| T7 | Track L: test loss after 300 draws against 30, per problem and family | Results | `docs/arena_v2/results/large_results.json` |
| F5 | Champion against the best basic rule per panel: loss ratio with 90% interval | Results | Track T evaluation |
| F6 | TD and TH decisions across panels (better, worse, equivalent, inconclusive) | Results | Track T evaluation |
| F7 | What theory adds: TE ablation per panel | Results | Track T evaluation |
| F8 | Atlas: task descriptors against the winning family | Discussion | atlas results |
| F9 | Crisis and tail scores, named episodes | Discussion | atlas section 10 results |
| F10 | Value at risk: exceedances over time for the T16 champion and the basic rules | Results | T16 evaluation |
| F11 | Allocation: cumulative wealth and drawdown, champion forecasts against benchmarks | Results | T17 evaluation |
| T4 | Confirmatory analyses E1-E4: claim, data window, result | Results | `docs/confirmatory/` |
| T5 | Compute: hours per track and per family | Appendix | `docs/arena_v2/COMPUTATIONAL_COST.md`, run logs |
