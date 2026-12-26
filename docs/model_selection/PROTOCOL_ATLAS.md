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

## 10. Tails, regimes and one graft (added 2026-12-22, before any track T model was fitted)

This section turns the question of section 1 towards stress: does the answer to "when does complexity pay"
change in crises and in the tails, and can one measured design property be transplanted? It adds analyses
(10.1, 10.2, 10.4, 10.7), candidate models (10.3, 10.6, 10.8) and one transplant (10.5); conditional extensions
are in 10.9. Nothing here replaces a champion chosen by section 3, except that the models of 10.3, 10.6 and 10.8
are ordinary candidates and may themselves be champions.

### 10.1 A crisis atlas (extends section 7)

Within the stress part and the normal part of each test window (section 7's labels), **every** model gets a tier
against the champion by the rules of section 3, with Holm's correction over the models of the task within that
part. A **stress champion** is also named: the lowest validation loss computed over the validation window's stress
periods only, committed with the champion. It is named only if those periods number at least 12 (monthly), 4
(quarterly) or 3 (annual); otherwise the entry says "too few stress periods". The stress champion is reported
beside the champion and replaces nothing. The question answered per task: is the model to use in a crisis the
same as the model to use on average?

### 10.2 Tail scores

Two scores per model and task, on the test window, compared with the champion by the paired bootstrap of section
3, Holm over the models of the task within each score. Descriptive: they change no champion, status or tier.

- **Shock-period loss**: the mean loss over the test periods whose realised target, standardised by its series'
  training standard deviation, is in the top 5% by absolute value. The periods are the same for every model.
- **Tail loss (ES5)**: the mean of the model's own largest 5% of losses.

Classification tasks use the shock-period loss on the periods where the event occurs; T13 uses the quarters with
the most failures (top 5%, at least two quarters); T11 and T15 have no tail score.

### 10.3 Markov-switching models

A Markov-switching autoregression with two regimes is added to the econometric family of every single-target
regression panel at horizon 1 and 12: regime-dependent mean and variance, common autoregressive coefficients,
order by BIC up to one year of lags (at most 4), estimated by maximum likelihood with the Hamilton filter, fitted
per series on the training part. The forecast weights each regime's forecast by the filtered (not smoothed)
probability, so it uses no future data. Code is new: `stochastica.regime_switching` only simulates. Tests must
show recovery of known parameters on simulated paths and that the filter at period t ignores data after t.

### 10.4 Which design property wins

Before any track T test prediction, each model in the registry is given these **traits** (yes or no), recorded in
`docs/model_selection/atlas_traits.json` with a one-line reason each: `linear_path` (the model is linear or has a
linear map from inputs to output in parallel with its other parts), `multiscale` (it reads the input at more than
one resolution or in patches), `state_space`, `recurrent`, `attention`, `convolution`, `tree_ensemble`,
`regime_gate`, `kernel`. Per task and trait: the relative test-loss difference between the best model with the
trait and the best without it. Across tasks: a sign test per trait, Holm over the traits; and the Spearman
correlation of that difference with `log_n`, one-sided in the written direction. Written expectations:
`linear_path` helps most in tasks with few samples (negative difference, rising with `log_n`); the others show no
evidence. This analysis states associations, not causes; 10.5 is the one causal check.

### 10.5 One transplant: a linear skip path

The single transplant of this protocol. In every regression panel at horizon 1, after the search: the two deep
models with the lowest validation loss are refitted with a linear skip path. A ridge regression on the flattened
window (penalty by validation loss from a grid of 13 values, 1e-4 to 1e2, log spaced) is fitted on the training
part, and the deep model, **with its searched settings unchanged**, is fitted on the ridge's training residuals;
the forecast is their sum. Three seeds, mean prediction, as for the search. Comparisons, Holm over tasks and the
two models: grafted against the same model without the graft (TG), and grafted against the ridge alone. The
grafted models were built from validation results, so like the combination of section 5 they are reported in
every entry and can never be champion. Written expectation: the graft helps in tasks with few samples and in no
task makes the deep model worse by more than the 2% band.

### 10.6 Extreme-value tails

For T16, a GARCH(1,1)-EVT model (McNeil and Frey, 2000) joins the econometric family: GARCH(1,1) with Student-t
innovations by maximum likelihood on the training part, then a generalised Pareto distribution fitted to the
standardised residuals beyond a threshold quantile chosen on validation from {0.90, 0.95}. It is an ordinary
candidate, judged by T16's quantile loss and its coverage tests.

### 10.7 Named crisis episodes

Each test window is also cut at named episodes where it covers them: the global financial crisis (2007-12 to
2009-06), the COVID shock (2020-02 to 2020-06), the 2021-06 to 2022-12 inflation surge (price, rate and FX tasks
only) and, for country panels, the country's Laeven-Valencia crisis years. Per episode: losses of the champion,
the stress champion, the best model of each category and the best basic rule, with bootstrap intervals over the
episode's periods (block of one quarter). Descriptive only; episodes with fewer than 4 periods are listed, not
scored. No synthetic shocks are applied to inputs: they say nothing about how models behave in real crises.

### 10.8 Regime-gated models

Two candidates join every regression panel at horizon 1, in the classical machine-learning family: a
**regime-gated ridge** and a **regime-gated gradient boosting model**. The gate is the filtered stress probability
p_t from the model of 10.3 fitted to the panel's target (pooled series: the cross-series mean of the target). Two
experts are fitted with sample weights p_t and 1 - p_t; the forecast is p_t times the stress expert plus
(1 - p_t) times the normal expert. Searched like other classical models (the experts' settings and the ridge
penalty; at most 300 draws). Ordinary candidates.

### 10.9 Conditional extensions

Each runs only if its condition holds by its deadline. If not, the entry says "not run" and why; nothing is
silently dropped. All are secondary: no result here changes a primary result, tier or hypothesis of sections 3 to
8.

| | Extension | Condition and deadline | What is measured |
|---|---|---|---|
| C1a | accounting-constrained neural drift, on simulated banks | none (simulated data from `worldsim`) | the drift projected onto {x : Cx = 0} against the same network unprojected: violation of the balance-sheet identities and share of insolvent banks over 40 simulated quarters, against the simulator's truth |
| C1b | the same on FDIC bank data | a window of at least 8 quarters not used in the work of Finding 29, available by 2027-02-28 | forecast loss of the bank block's variables, projected against unprojected |
| C2 | contagion network on real data | bilateral cross-border banking claims (BIS locational statistics) obtainable and passing a data check written before download, by 2027-01-31 | the existing contagion GNN against a ridge on the same node inputs, for next quarter's change in claims; otherwise the GNN is reported on simulated networks only |
| C3 | tail dependence across assets | T16 built | next day's 1% and 5% value at risk of the equal-weight portfolio of T16's 15 series: GARCH margins with a Student-t copula against historical simulation and against the best direct quantile model of T16 |
| C4 | horizon 12, stage C | section 8 | as section 8 |

**If compute or time runs short**, the order of dropping is C3, then C2, then C1b, then stage C of section 8;
10.1 to 10.8 run with the primary panels and are not dropped.

### 10.10 Left for later

Not in this protocol: joint micro to global coupling, a regime-switching graph SDE, a router over all tasks,
iterative transplants with knockouts, and symplectic or Hamiltonian layers. Each needs the atlas's results first
and test data that this protocol has not already used.

## Amendments

| Date | Change | Why | Results seen before the change |
|---|---|---|---|
| 2026-12-27 | [PROTOCOL_IMPROVEMENT.md](PROTOCOL_IMPROVEMENT.md) added: HX4's combination is also compared with the basic rule (X1), with shrinkage towards the basic rule (X2) and a switch to the basic rule after turbulent periods (X3) beside it, on the track T panels only. It fixes one detail HX4 left open: basic rules and theory regressions are eligible for the combination, and a deterministic model's prediction serves every seed. Nothing in sections 1 to 10 changes | the Track L results suggested these ideas, so they need rules written before any track T test prediction, on data that did not suggest them | Track L test results, assignments version 2 and the regime split (bf18240); track T: manifests and descriptors only, no model fitted |
| 2026-12-26 | Task descriptors of section 4 computed by `prometheus.selection.descriptors` and written to [manifests/descriptors.json](manifests/descriptors.json), one entry per panel with its fingerprint. The file sits beside the manifests, not in them, because the panel builders rewrite their manifests; it is written once and refuses a different second version. Details section 4 did not fix: the AR orders are compared on one common sample, and predictability uses that sample's variance; a series enters only with at least 20 training values and a non-zero variance (T09_lv keeps 6 of 18 series, T19 136 of 148; the rest have no event or too few years); T16 is daily, with 252 periods a year and at most 252 lags; `inputs` is not defined for T15 (text); T17 is left out (a decision layer, not a task with its own target); classification panels use their 0/1 target, as section 4 says | section 4 must be computed before any track T test prediction; these choices were needed to compute it | training parts only (each panel rebuilt with its fingerprint checked and the test part removed). No validation or test value was read for the descriptors. No track T model fitted |
| 2026-12-26 | Trait table completed for track T ([atlas_traits.json](atlas_traits.json), `updated` block). Planned entries whose code now exists are marked written, with reasons read from that code. `text_hybrid` gets its traits: the text CNN encoder's. The text networks gain `linear_path`, because their linear head reads the lexicon shares directly; the text CNN and the text hybrid gain `multiscale`, because they use three kernel widths. Eight entries are added for code names with no entry: `lightgbm_quantile`, `lightgbm_poisson` and six theory regressions. A `names` map ties each code name to its entry per panel, where the names differ or would collide (T15's `cnn` and `transformer` are not the arena's). `traits.resolve` reads the map, and a test checks that every learned model in the track T plan resolves to a fixed entry | the 2026-12-22 table was written before these models' code existed. Without the map, T15's networks would have been read with the arena's traits, and eight models had no entry | Track L search finished and its champions committed (aacc7ae); its evaluation not started, so no Track L test prediction exists. No track T model fitted |
| 2026-12-22 | 10.2 made exact while writing `prometheus.selection.tails`: the realised target is centred on its series' training mean as well as scaled; samples tied at the 5% threshold are all kept; losses of chosen samples are averaged per target date; the p-value is two-sided from the block bootstrap of the statistic itself (ES5 recomputed on every resample) | 10.2 did not fix these details | as the row below; no model fitted since |
| 2026-12-22 | Trait table written: [atlas_traits.json](atlas_traits.json), checked by `prometheus.selection.traits`. Clarifies 10.4: traits are read from each model's code, `linear_path` counts the input window only (not static per-entity values), the analysis covers learned models only (basic rules, the combination and the grafted models are excluded), hybrid controls and R-only refits carry their model's traits, and models not yet written are entered from their written design (one, the text hybrid, left open until designed, before its first test prediction) | section 10.4 named the traits but not these edge cases | as the row below; no model fitted since |
| 2026-12-22 | Section 10 added (crisis atlas, tail scores, Markov-switching models, design traits, one linear-skip transplant, GARCH-EVT, named episodes, regime-gated models, conditional extensions C1 to C4) | to ask whether the atlas's answers hold in crises and in the tails, and to test one transplantable design property, before any result could steer it | Track L search running (about 83% of planned work), no Track L champion named, no Track L test prediction; track T: panels T01, T02, T03, T12 built (dates and counts only), no model fitted; no horizon-12 panel |
