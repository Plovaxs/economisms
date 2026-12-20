# Atlas of models for economic tasks: protocol

Research evidence only. Nothing here is a forecasting product or investment advice, and the repository's
research-only NO-GO status is unchanged. The working title is not fixed.

Written on 2026-12-20. **What had been seen.** Track B of the second arena: its test results (H1 to H6, leaderboards)
had been read. Track L: its search was running, no Track L champion had been named and no Track L test prediction
existed. Track T: the panels T01, T02, T03 and T12 had been built (dates and counts only); no Track T model had been
fitted. No horizon-12 panel existed. Changes after this point go in the amendments table with what had been seen.

This protocol adds to [PROTOCOL.md](PROTOCOL.md) (assignments and their status) and
[PROTOCOL_PANELS.md](PROTOCOL_PANELS.md) (the track T panels). Where they set a rule, that rule stands.

## 1. Question

Across economic tasks, **when does model complexity pay?** For each task: which model, which equally good
alternatives, at what cost, and what can be measured about why. Across tasks: which measurable properties of a task
predict whether a deep model, a classical machine-learning model or a simple or theory-based model does best. No
family is presumed best, and a task may get no model beyond its basic rule.

## 2. Evidence

| Source | Role |
|---|---|
| Track T panels (T01 to T19, horizon 1) | **primary**: test windows untouched when this was written |
| Track L (N1 to N3, 300 and 3,000 draws) | secondary for the cross-task analyses: the same test months as track B, which had been read |
| Track B (N1 to N3, E problems) | descriptive only |
| Horizon-12 panels (section 8) | primary for the horizon comparison; run later |

Every cross-task analysis is reported on the primary tasks alone, and again with N1 to N3 added (flagged).

## 3. The atlas entry of a task

Each task with a panel gets an entry in a fixed format. All comparisons use the panel's test window, the paired
moving-block bootstrap of PROTOCOL_PANELS.md section 5 (block one year of periods, 20,000 resamples, seed 0; plain
bootstrap for T11 and T15), and the loss of that section.

1. **Champion**: lowest validation loss over every family, committed before any test prediction (as before).
2. **Status**: champion against the best basic rule, the rules of PROTOCOL.md section 5.
3. **Tiers.** Every other evaluated model is compared with the champion, as a relative difference in test loss:
   - **equivalent alternative**: the 90% interval of the difference lies within ±2% of the champion's loss (two
     one-sided tests at 5%). Only these are called alternatives.
   - **worse**: higher loss, Holm-adjusted p < 0.05, Holm's correction over all models of the task.
   - **better on test**: lower loss, Holm-adjusted p < 0.05. Reported and flagged; the champion is **not**
     replaced, because a choice made on the test window would no longer be tested.
   - **inconclusive**: everything else. Never called an alternative: "not shown different" is not "the same".
4. **Family and category** of each model, from the model registry: basic rule, econometric (including the theory
   models of PROTOCOL_PANELS.md section 8.2), classical machine learning, compressed, deep, hybrid, quantum only.
   For the cross-task analyses these are grouped into three categories: **simple** (basic, econometric, theory),
   **classical ML** (classical machine learning, compressed), **deep** (deep networks and hybrids). Quantum-only
   models are reported, not grouped.
5. **Cost**: measured search and fit seconds, number of parameters.
6. **Economic value** where the task defines one: T16 coverage (Kupiec, Christoffersen), T17 realised utility,
   Sharpe ratio and drawdown, classification measures for T08, T09, T11 and T18.
7. **Reasons, in two labelled kinds.**
   - *Measured*: results of the ablations (TE: theory inputs; TH: the circuit; R-only refits), of the regime split
     (section 7) and of the cross-task analyses (section 5). Stated with their numbers.
   - *Interpretive*: an explanation from economic theory or from the model's design. Written as a hypothesis, names
     the measured result it relates to, and is never stated as a finding.

## 4. Task descriptors (fixed now, computed from training parts only)

Computed for each panel from its **training part only**, before any test prediction of that panel, and written to
the panel's manifest. No descriptor is added after test results exist.

| Descriptor | Definition |
|---|---|
| `log_n` | log of the number of training samples |
| `series` | number of series (entities) |
| `periods_per_year` | 12, 4 or 1 (cross-section and text: not defined) |
| `predictability` | 1 minus the residual variance of an AR model (order by BIC, at most one year of lags) over the target's variance, training part, mean over series |
| `nonlinearity` | share of series whose AR residuals reject independence in the BDS test (dimension 2, distance 0.7 standard deviations, 5%) |
| `persistence` | first-order autocorrelation of the target, mean over series |
| `tails` | excess kurtosis of the target, median over series |
| `seasonality` | share of the target's variance explained by calendar-month (or quarter) dummies, mean over series |
| `inputs` | channels times window length |

Time-series descriptors are not defined for T11 and T15; those two tasks enter only the analyses that do not need
them. Classification tasks use the target's own series (0 or 1) where a definition applies.

## 5. Cross-task hypotheses

Outcomes per task: **D**, the relative test-loss difference of the best deep model against the best classical
model (the TD comparison of PROTOCOL_PANELS.md, negative when deep is better); **G**, the relative loss reduction
from E inputs for the champion's family (the TE comparison); **W**, the category of the champion.

| | Hypothesis | Test | Written expectation |
|---|---|---|---|
| HX1 | D falls (deep does relatively better) as `log_n` and `nonlinearity` rise | Spearman rank correlations across tasks, one-sided | weak evidence at most: about 20 tasks |
| HX2 | in tasks with `log_n` below the median, the best simple model is equivalent to or better than the best deep model | per task, the tier rule of section 3; count, with a sign test | holds in most of them |
| HX3 | G is larger in tasks with fewer training samples | Spearman correlation of G with `log_n`, one-sided | weak evidence at most |
| HX4 | an equal-weight combination of the three models with the lowest validation losses is not worse than the champion | per task, the tier rule; Holm over tasks | holds in most tasks; better in some |
| HX5 | no hybrid is better than its classical-layer control in any task | TH comparisons, Holm over tasks | holds (replicates track B) |

Holm's correction runs over the correlations of HX1 and HX3 together. With about twenty tasks the power of HX1 and
HX3 is low; "no evidence" is never read as "no effect", and the correlations are reported with bootstrap intervals.

**The combination** of HX4 averages predictions (probabilities for classification, quantiles for T16, counts for
T13). It is a competitor reported in every entry, but it can never be champion: it was formed from validation
losses, and choosing it on validation would use those losses twice.

**Leave one task out.** For each primary task, its champion category W (simple, classical ML, deep) is predicted
from the other tasks: k nearest neighbours (k = 3, descriptors standardised over the other tasks, Euclidean
distance, ties to the category of the nearest neighbour). Accuracy is compared with always predicting the most
common category among the other tasks, and with a permutation test (10,000 permutations of W, seed 0). The same is
done for "champion better than the basic rule" (yes or no). This tells whether the atlas can suggest a model family
for an economic task it has not seen; the expectation is accuracy a little above the baseline, not significant.

## 6. Order of the analyses

The atlas and section 5 are computed only after every primary panel has its champion committed and its test
evaluation done. Track L's evaluation and assignments version 2 follow PROTOCOL.md. Nothing in this protocol runs
while the Track L search runs.

## 7. Regimes

Each test window is split into stress and normal periods: US recession months from the NBER labels already in the
repository; for country panels, also the country's systemic banking crisis years from Laeven and Valencia (2026).
Within each part the champion is compared with the basic rule and with its alternatives, by the same rules. This
is descriptive: it changes no champion, status or tier, and Holm's correction is applied within the regime
analysis only.

## 8. A second horizon (run later)

**Target.** Direct forecasts, one model per horizon. For targets that are changes or growth rates, the cumulative
change from the forecast period to h periods ahead; for levels (rates, liquidity), the level h periods ahead.
h = 12 for monthly panels, 4 for quarterly. The split rule of PROTOCOL_PANELS.md section 2 applies to the new
target dates, with a gap of h periods. Overlapping targets make errors dependent; the block bootstrap covers this,
at the cost of fewer effective observations.

**Stage B (first):** N1 inflation (rebuilt as a track T panel), T01 PPI, T02 unemployment, T03 GDP growth, T07
interest rates. These are the tasks where a one-year horizon matters for policy.

**Stage C (after B):** T04 exchange rates, T05 their volatility, T06 commodities, T12 liquidity, T13 bank failures,
T14 retail sales, T19 capital flows, N2 volatility, N3 excess returns.

N1, N2 and N3 at horizon 12 cover test months whose horizon-1 results were read in track B, so they are
secondary, as in section 2.

**Not given a second horizon:** T08 (event-based, the next meeting), T09 (already two years ahead), T10 (annual,
short), T11 and T15 (no time order), T16 (one-day value at risk is the standard), T17 (built on other panels), T18
(a nowcast), T20 (a scoring task over the others).

**When and how.** The horizon-12 panels run after every horizon-1 track T evaluation has finished and after a
break of at least three days, to let the machine cool and be checked (battery, fans, dust). They run whatever the
horizon-1 results are: this rule is written now so that the decision cannot depend on them. Same models, search
and rules as the horizon-1 panels; at most 12 workers, fewer if the processor package stays above 95 °C. Stage B
runs before stage C. If time or compute runs out, what has finished is reported and the rest is listed as not
run. Per panel, TD and TH are tested as at horizon 1, with their own Holm families; the change from horizon 1 to
horizon 12 in D and in the champion's category is reported descriptively.

## 9. Limits written in advance

About fifty models, no pretrained language model, data mostly from the United States and OECD countries, no
real-time data vintages, one machine. The atlas describes these models on these tasks with these data; it is not
a ranking of all of machine learning in economics.

## Amendments

| Date | Change | Why | Results seen before the change |
|---|---|---|---|
