# Improving on the basic rule without reusing seen test data: protocol (2026-12-27)

Research evidence only. Nothing here is a forecasting product or investment advice, and the repository's
research-only NO-GO status is unchanged. Nothing here changes a champion, a status, a tier or an assignment.

Written and committed **before** any number of this protocol was computed, and before any track T model was
fitted. What had been seen when it was written:

- the Track L test results: L1 to L9 (951dc7a), assignments version 2 (3825f35), and the regime split of the
  champions (bf18240). In the regime split, N2's champion lost its advantage over persistence in turbulent
  months, and on N3 no model beat the historical mean. **These results are where the ideas below came from.** So
  the ideas are tested only on data that played no part in forming them;
- for track T: panel manifests (dates, counts, channels, fingerprints) and the task descriptors (training parts
  only). No validation or test value of a track T panel, and no track T model.

## 1. Question

On the Track L problems, the models mostly did not beat the basic rule. Can three simple, widely used ways of
using a model's forecast **together with** the basic rule do better than the basic rule, on panels whose test
data have not been seen? The Track L models are not retuned, and their test months are not used to judge
anything here (section 6).

## 2. What already covers part of this

- **HX4** ([PROTOCOL_ATLAS.md](PROTOCOL_ATLAS.md) section 5): an equal-weight combination of the three models with
  the lowest validation losses, compared with the **champion**. It can never be champion. This protocol reuses
  that combination unchanged and adds one comparison: against the **basic rule** (X1).
- **Section 10.8 of the atlas protocol**: regime-gated ridge and gradient boosting, searched like any classical
  model. They learn a gate. X3 below learns nothing. It switches between the champion and the basic rule on a
  trigger fixed in advance.

## 3. Panels

Every primary track T panel at horizon 1 that has a committed champion and a test evaluation, with these
exceptions:

- T16 (value at risk) is left out of X2 and X3: mixing a quantile forecast with historical simulation changes its
  coverage, and that is a different question. T16 stays in HX4 as the atlas protocol says.
- T17 and T20 are not searches. They have no champion of their own.
- X3 needs a time order and the scaled squared loss. It runs on the regression panels with a time order (T01 to
  T07, T10, T12, T14, T19 if it runs). It does not run on T11 or T15, which have no time order, or on the
  classification and count panels.

Horizon 12 is not in this protocol.

## 4. The three candidates

Notation, per panel: **b** is the basic rule with the lowest validation loss, as in [PROTOCOL.md](PROTOCOL.md)
section 5. **c** is the champion. Predictions are per refit seed. A deterministic model (a basic rule, a theory
regression) has the same prediction for every seed. Each candidate's test loss is computed per seed, averaged
over seeds, then averaged per target date, as for every model in the arena.

**X1, combination against the basic rule.** The combination is HX4's: the equal-weight mean of the predictions of
the three models with the lowest validation losses (probabilities for classification, counts for T13). HX4 does
not say whether basic rules and theory regressions are eligible. They are, like any evaluated model, and a
deterministic model's prediction is used for every seed.

**X2, shrinkage towards the basic rule.** The forecast is λ·c + (1 − λ)·b, with λ taken from
{0, 0.1, …, 1}. λ minimises the mean validation loss over seeds. A tie goes to the smaller λ, towards the basic
rule. With λ = 0, X2 is the basic rule. That is reported as such, and the comparison is not tested.

**X3, switching in turbulent periods.** The forecast for a target date is b if the latest turbulence known at the
forecast date is above a threshold, and c otherwise:

- the turbulence of a sample is |target − the series' training median| / the sample's scale, as in
  [ROBUSTNESS_PROTOCOL.md](ROBUSTNESS_PROTOCOL.md). The turbulence of a date is its mean over that date's samples;
- the latest known turbulence for target date d is that of date d − h (h = 1 here) on the panel's date grid. If
  d − h is a gap, the last date before it that has a value is used. If no date before d has a value, c is used;
- the threshold is the 80th percentile of the date turbulence over the **training** dates.

The trigger reads only targets observed by the forecast date and training-part statistics. It never reads a
forecast.

None of the three can become champion. Each is formed from validation results: X1 and X2 directly, and X3 through
c. Choosing one of them on validation would use those results twice, as the atlas protocol says for HX4.

## 5. Comparisons and decisions

For each panel and candidate, the candidate's test loss is compared with b's (the primary comparison) and with c's
(secondary). The comparison is the paired moving-block bootstrap of [PROTOCOL_PANELS.md](PROTOCOL_PANELS.md)
section 5: a block of one year of periods, 20,000 resamples, seed 0, and the plain bootstrap for T11 and T15.
Decisions are better, worse, equivalent (90% interval within ±2% of b's loss) or inconclusive
(`arena.v2.statistics.decide`). Holm's correction runs over the panels, separately for X1, X2 and X3, on the
primary comparisons. The secondary comparisons are descriptive and get no correction.

Reported beside the decisions: the λ of X2 for every panel, the share of test dates on which X3 used b, and
X3's threshold.

**Expectations, written now.**

- X1 is better than the basic rule on a few panels and inconclusive on most. It is rarely worse.
- X2's λ is small where the champion does not beat the basic rule. X2 is rarely worse, because λ can be 0.
- X3's trigger is a lagged version of the regime split's contemporaneous one, so it should be weaker. X3 is
  mostly equivalent or inconclusive.

## 6. The Track L problems and the prospective windows

- **N1 to N3 (Track L).** The ideas were formed from these test months. X1 to X3 may be computed on them only
  after the track T results of section 5 are written. They are then labelled exploratory and enter no Holm
  family and no decision.
- **Prospective windows** (US CPI after 2026-10, S&P 500 after 2026-11-23). These are not used here. The frozen
  confirmatory protocol is unchanged. A test on them would need its own written rules, committed before the data
  it reads exist.

## 7. What the results can and cannot change

They change no champion, status, tier, hypothesis of the other protocols, or assignment. A candidate that is better
than the basic rule after Holm is named in the panel's atlas entry as an option. It enters an assignment version
only under rules written later and tested on data not used here.

## 8. What the track T evaluation must store

The track T evaluation has not been written yet. Per panel, it must store the validation and test predictions of
every refit seed for: the champion, the three models with the lowest validation losses, and every basic rule. It
must also store the targets, series, scales and target dates needed for the turbulence of section 4. The arena's
evaluation files (`arena.v2.large_eval.predictions`) already have this form.

## 9. Code

`prometheus.selection.improve`: the combination, the choice of λ, the shrinkage, the date turbulence and the
switch, with unit tests on synthetic data only. It reads no panel. It is wired into the track T evaluation when
that is written.

## Amendments

| Date | Change | Why | Results seen before the change |
|---|---|---|---|
