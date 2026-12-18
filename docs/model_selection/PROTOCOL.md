# Task-specific model selection: protocol

Research evidence only. Nothing here is a forecasting product or investment advice, and the repository's
research-only NO-GO status is unchanged. No model is "approved" for use by this protocol (section 6).

Written on 2026-12-19, **before** the task-to-model assignment matrix, the champion-against-basic-rule
comparisons and the multi-objective rankings of section 5 were computed. The test-window losses of the second
model arena (`docs/arena_v2/`) had already been read when this was written, so every assignment made from them
is **descriptive, not confirmatory**; the rules below only stop the assignments from being tuned to look good.

## 1. Question

For each economic task, which model, if any, should a module of this repository use, and on what evidence? No
model family is presumed best. A task may get no model.

## 2. Evidence base

1. The second model arena (`prometheus.arena.v2`): 7 problems, 44 to 56 evaluated models per problem, 339 searches of 30 draws,
   362 evaluations, validation-only champion choice committed before any test prediction
   (`docs/arena_v2/manifests/champions.json`). This is the only evidence used to assign models, because it is
   the only benchmark here in which every model family met the same data, splits, budget and decision rule.
2. Track L of the second arena (up to 300 draws per model, 3,000 for the classical machine-learning models),
   once its evaluation exists. It produces a **new version** of the assignments (section 7); it never edits the
   earlier one.
3. The first model arena (`docs/arena/`) and the repository's earlier studies (Findings 3 to 31) are listed per
   task as related evidence. They used other rules and are not mixed into the assignment.

Optimisation draws, training epochs, seed repetitions and test months are different things. Only test months
enter a statistical comparison, and they are treated as dependent (moving-block bootstrap, block 12).

## 3. Tasks

Every task named in the request is in the task registry (`prometheus.selection.tasks`) with one of these
statuses:

- `benchmarked`: at least one arena problem measures it;
- `related_evidence_only`: the repository studied it, but not in a comparable benchmark;
- `not_studied`: no data or study here; the reason is written down.

A task is never given a model because a model exists that could be run on it.

## 4. Champion and challengers (per arena problem)

- **Champion**: the evaluated model with the lowest validation loss on the problem, over every family, track B.
  Validation only; test losses play no part.
- **Challengers**: the best model by validation loss of each other family, up to three, in validation order.
- Models that failed are not eligible and are listed with their failure (there were none in the main study).

## 5. Status of an assignment, and the comparisons behind it

For each problem, the champion is compared with the problem's basic rule (the basic rule with the lowest validation loss, as in
`prometheus.arena.v2.report.baseline_of`) on the test window (paired moving-block
bootstrap, block 12, 20,000 resamples, seed 0; `prometheus.arena.v2.statistics.compare`). Holm's correction is
applied over the seven problems.

| Status | Rule |
|---|---|
| `provisional` | pre-specified problem (track N), and the champion is better than the basic rule (Holm-adjusted p < 0.05, lower loss) |
| `experimental` | exploratory problem (track E) whose champion is better than the basic rule; the test window had been read by earlier studies |
| `basic_rule_only` | the champion is the basic rule itself, or it is not better than the basic rule; the router then returns the basic rule's name and says no model was shown to beat it |
| `approved` | never given here: it would need a confirmatory test on untouched data and an end to the NO-GO status |
| `rejected` | a model that was evaluated and is worse than the basic rule (Holm-adjusted) |

For classification problems the same rule is applied to the arena's loss for them, the Brier score; F1, recall, ROC-AUC and the other measures are reported beside it.

**Multi-objective ranking (descriptive).** For each problem, models are ranked on four measures already
recorded: test loss, standard deviation of the test loss over seeds, fit time, and the distance of the 90%
interval coverage from 0.90. Weight profiles are fixed here, per kind of task:

| Profile | Loss | Seed spread | Fit time | Coverage error |
|---|---|---|---|---|
| forecasting (inflation, return) | 0.6 | 0.2 | 0.1 | 0.1 |
| risk (volatility) | 0.5 | 0.2 | 0.1 | 0.2 |
| classification (recession) | 0.7 | 0.2 | 0.1 | 0.0 |

Each measure is turned into a rank among the problem's models before weighting. The Pareto front over (test
loss, fit time) is reported. Sensitivity: every weight vector on a grid of step 0.1 over the simplex is tried,
and the share of vectors under which each model ranks first is reported. Because these use test losses, they
never change a champion or a status.

## 6. Routing

The router (`prometheus.selection.router`) reads a versioned assignment manifest
(`docs/model_selection/assignments.json`). For a task (and, where the task has several problems, a market or
panel) it returns the assignment with its status and evidence, or an explicit `insufficient_evidence` answer.
It never substitutes another model; a fallback is only one of the listed challengers, and only when asked for by
name. Promotion and rollback append to the manifest's history; nothing is deleted.

## 7. Versions

Version 1 of the assignments comes from the main study (track B). When the Track L evaluation exists, version 2
is computed with the same rules from the 300-draw selections, and the change from version 1 is reported. The
active version is a field of the manifest; switching back is a rollback, recorded in the history.

## 8. What this protocol does not do

It does not run new benchmarks for the tasks that have none; those are listed as gaps with what they would
need. It does not run anything on quantum hardware. It does not touch the confirmatory data or the
prospective windows.

## Amendments

| Date | Change | Why | Results seen before the change |
|---|---|---|---|
| 2026-12-19 | `rejected`: Holm's correction for "worse than the basic rule" runs over the models of one problem (every eligible model against that problem's basic rule) | The rule above did not name the family | None of these comparisons had been computed |
