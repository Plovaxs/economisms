# Methodology (draft chapter)

> **Status: working draft, written with AI assistance from the repository's own protocols.** It is
> a starting structure for the author to check, correct and rewrite in their own words. Check your
> university's rules on AI-assisted writing before using any of it. Numbers from the protocols are
> quoted with the file they come from; every result is a placeholder `[RESULT: ...]` until the
> analyses have run. Where this draft and a protocol differ, the protocol is right.

## 1. Research design

The thesis asks one question across many economic tasks: **for each task, which model family, if
any, should be used, and on what evidence?** No family is assumed best, and a task may end with no
model that beats a simple rule (`docs/model_selection/PROTOCOL.md`, section 1).

The evidence comes in three layers, each with its protocol written before its results:

1. **The second model arena** (`docs/arena_v2/PROTOCOL.md`): seven problems on which every model
   family met the same data, splits, search budget and decision rule. Its champions were named from
   validation losses and committed before any test prediction
   (`docs/arena_v2/manifests/champions.json`).
2. **Track L**, a longer search on the same problems (up to 300 draws per searched model and 3,000
   for the classical machine-learning models). It produces a second version of the task-to-model
   assignments and never edits the first (`docs/model_selection/PROTOCOL.md`, section 7).
3. **Track T** (`docs/model_selection/PROTOCOL_PANELS.md`), which extends the comparison to new
   tasks: inflation, unemployment, growth, exchange rates, commodities, yields, monetary policy,
   banking crises, public debt, credit default, liquidity, bank failures, retail sales, sentiment,
   value at risk, asset allocation, recessions and capital flows. The atlas protocol
   (`docs/model_selection/PROTOCOL_ATLAS.md`) adds cross-task questions: which design property wins
   where, and how models behave in crises and tails.

A separate **confirmatory protocol** (`docs/CONFIRMATORY_PROTOCOL.md`, frozen 2026-11-26 and
archived under DOI 10.5281/zenodo.24557019) tests a small number of earlier findings on data that
did not exist, or had not been read, when it was frozen. Everything else in the thesis is
exploratory and is labelled so.

## 2. Data

All data are public. Each file is downloaded once; its address, licence, download time and SHA-256
digest are recorded in a manifest committed with the code (`docs/model_selection/manifests/
track_t_data.json`, `docs/arena_v2/DATASET_INVENTORY.md`), and every build checks the digest before
reading. The main sources are the OECD (prices, unemployment, national accounts, short rates), the
U.S. Bureau of Labor Statistics, the Federal Reserve Board (the H.15 release, the
Gürkaynak-Sack-Wright zero-coupon curve, FOMC decisions and calendars), the FDIC (every bank failure
since 1934), the Jordà-Schularick-Taylor Macrohistory Database (release 6), the Laeven-Valencia
(2026) crisis database, the IMF (balance of payments), the World Bank Pink Sheet of commodity prices (through a
Kaggle mirror), the Kenneth French data library (portfolio returns), the Loughran-McDonald finance
dictionary, and Kaggle datasets (exchange rates, credit-card default, financial sentiment, and the
macro, S&P 500 and Fed-rate datasets used by the arenas). Panel-by-panel sources, transformations and
exclusions are in the amendment table of `PROTOCOL_PANELS.md` and in each panel's manifest
(`docs/model_selection/manifests/panels/`).

Data windows that the confirmatory protocol reserves (U.S. CPI after 2026-10, the S&P 500 after
2026-11-23) are not read by any exploratory analysis; for this reason the CPI used in Track T stops
at December 2025.

## 3. Forecasting problems

Every task is cast in one shape: at the end of period *t* a model reads a window of input channels
ending at *t* and forecasts the target of period *t + 1* (one month, quarter, year or day ahead,
depending on the panel). A panel holds one or more series (countries, portfolios, maturities); each
series is standardised with the statistics of its own training samples.

**Timing of information.** A channel may only use values published by the forecast date. Where
publication lags are known they are applied (for example, unemployment is read one month late and
national accounts one quarter late); targets that become known only with a delay, such as NBER
recession dates, are never read as inputs, and the simple rules read them with the delay. Real-time
vintages are not available, so revised data are used throughout; this is a stated limit. Every
panel is checked for look-ahead before any model is fitted: it is rebuilt from the raw data as they
stood at three cut dates, and every row up to each cut must equal the full build
(`prometheus.selection.panels.core.lookahead`). All panels passed with zero problems.

**Splits.** Samples are split by target date: the first 60% of target dates for training, the next
20% for validation and the rest for test, with a gap of one horizon between parts. Panels with
several series split on the same dates, so a date belongs to one part for every series. Two tasks
have no time order (credit-card default and sentence sentiment) and use a stratified random split
with seed 0; sentences duplicated across the file are removed first.

**Theory-derived inputs.** Each panel has two groups of channels: R (the target's own past and raw
data) and E (inputs named by economic theory, `PROTOCOL_PANELS.md` section 8), for example the
Taylor-rule gap, the credit-to-GDP gap, the Sahm indicator, the term spread, HAR volatility terms or
the debt-dynamics term. The TE ablation refits the champion family without the E channels to measure
what theory adds.

## 4. Models

The same families are offered to every panel that can read them (`PROTOCOL_PANELS.md` section 3):

- **Basic rules:** persistence, the historical mean, a recent mean, a seasonal rule where the
  frequency has seasons, and zero change where that is meaningful. For a classification they become
  the last outcome and base rates; for value at risk, historical simulation and RiskMetrics.
- **Econometric models:** AR, ARIMA, exponential smoothing, the GARCH family, and the theory models
  of section 8.2 (Phillips curve, Okun's law, uncovered interest parity, purchasing power parity,
  HAR, the Taylor rule, the Schularick-Taylor credit logit, the debt identity, permanent income, the
  Estrella-Mishkin term-spread probit and a Markov-switching model).
- **Classical machine learning:** eleven models from regularised linear models to gradient boosting.
- **Deep networks:** 22 architectures (recurrent, convolutional, attention-based and others), three
  compressed models, and six hybrids in which a variational quantum circuit (simulated exactly)
  replaces one layer, each with four controls; and two quantum-only models.
- **Task-specific families:** for counts, Poisson and negative binomial regression; for quantiles,
  filtered historical simulation, GARCH with an extreme-value tail and quantile regression; for text,
  TF-IDF with linear and boosted classifiers and networks trained from scratch (no pretrained
  language model is used, so no outside weights enter); for allocation, a mean-variance decision
  layer over the return and volatility forecasts.

**Search.** Each searched model's settings are chosen by Optuna's TPE sampler (seed 100) on the
validation loss: 30 draws, the first 15 random, at most 150 epochs with early stopping after 15
epochs without improvement. The chosen settings are refitted with seeds 0 to 4, and the loss of a
stochastic model is the mean over the five fits.

## 5. Losses and decisions

- Regression: squared error divided by the series' training variance, averaged over series per
  target date.
- Classification: the Brier score; F1, recall, MCC, ROC-AUC and PR-AUC are reported beside it.
- Count: the Poisson deviance. Quantile: the pinball loss at 1% and 5%, with Kupiec and
  Christoffersen coverage tests. Allocation: mean realised utility with risk aversion 5 and a
  transaction cost of 10 basis points per unit of turnover, with the Sharpe ratio and maximum
  drawdown reported.

**Champion.** For each panel the champion is the model with the lowest validation loss over every
family, committed to a file before any test prediction. Test losses never change a champion.

**Comparisons.** On the test part the champion is compared with the panel's best basic rule by a
paired moving-block bootstrap of the per-date loss difference (block of one year of periods, 20,000
resamples, seed 0; a plain bootstrap for the two cross-sections). Holm's correction is applied over
the panels. A difference is called *better* or *worse* only when significant after correction,
*equivalent* when the 90% interval lies within ±2% of the reference's loss, and *inconclusive*
otherwise. Two families of hypotheses are fixed in advance: **TD** (the best deep model against the
best classical one) and **TH** (the best hybrid against the same network with a classical layer in
place of the circuit), each corrected by Holm's method across panels.

**Status of an assignment** (`docs/model_selection/PROTOCOL.md`, section 5): *provisional* when a
pre-specified champion beats the basic rule; *experimental* when the evidence comes from a window
that earlier studies had read; *basic rule only* when nothing beats the simple rule. No model is
ever *approved* by these exploratory analyses.

## 6. Cross-task analyses (atlas)

Task descriptors computed from training parts only (sample size, persistence, tail weight,
seasonality, signal-to-noise and others) are related to which family wins
(`PROTOCOL_ATLAS.md` sections 4 and 5). Crisis periods and named episodes are scored separately,
tail losses are reported, and one transplant is tested: a linear skip path added to the deep
champion (`PROTOCOL_ATLAS.md` section 10).

[RESULT: which descriptors predict the winning family]

## 7. Validity and limits

- **Exploratory, not confirmatory.** The second arena's test windows had been read before the
  model-selection protocol was written, so assignments made from them are descriptive. Only the
  confirmatory protocol's analyses carry a confirmatory label.
- **Revised data.** No real-time vintages; publication lags are applied where known.
- **Small samples on some panels.** Annual crisis panels have few events (106 positive targets in
  T09's training part, 12 in T09_lv's), and some test parts may hold almost none.
- **Label quality.** The sentiment file contains 514 pairs of identical sentences with conflicting
  labels; they are removed, which leaves the negative class small.
- **Single maintainer.** The protocols are registered by the person who runs the analyses; the
  Zenodo anchor proves when they existed, not that they were reviewed.
- **Compute.** Searches are bounded (30 draws per model on Track T); larger budgets might change
  close rankings. Track L measures how much.

## 8. Reproducibility

Every result file is generated by code in the repository from digest-checked data; figures and
tables are generated from the result files. Commands are in `docs/REPLICATION_GUIDE.md` and
`docs/arena_v2/METHODOLOGY.md` ("Reproducing"). The protocols' amendment tables record every change
made after a protocol was written, with its date and what had been seen at the time.

[RESULT: environment, hardware and total compute, from `docs/arena_v2/COMPUTATIONAL_COST.md` and
the Track T run logs]
