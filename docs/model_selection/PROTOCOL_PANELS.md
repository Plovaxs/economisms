# New task panels (track T): protocol

Research evidence only. Nothing here is a forecasting product or investment advice, and the repository's
research-only NO-GO status is unchanged.

Written on 2026-12-19, **before any of the data named here was downloaded or opened**. Only the sources' public
descriptions (licence, frequency, listed span) were seen; they are in
[DATASET_CANDIDATES.md](DATASET_CANDIDATES.md). The owner allowed any relevant source, not only Kaggle
(2026-12-19). Changes after this point go in the amendments table with what had been seen.

## 1. Purpose

Give the 20 tasks without a benchmark one each, so that the task-to-model assignment
([PROTOCOL.md](PROTOCOL.md)) can cover them. Each panel is its own model selection problem. No family is presumed
best; a panel may end with no model that beats its basic rule.

## 2. Panels

Horizon one step ahead in the panel's own frequency unless stated. "Split" is by target date: the first 60% of
target dates train, the next 20% validation, the last 20% test, rounded to whole periods, with a gap of one horizon
between parts. The exact dates are fixed by this rule when the data are built and written to the panel's manifest
before any model is fitted.

| ID | Task | Source | Target | Kind |
|---|---|---|---|---|
| T01 | PPI | BLS API, PPI all commodities and its major commodity groups (`WPU00000000`, `WPU01` to `WPU15`) | next month's log change of each index | regression panel |
| T02 | Unemployment | OECD SDMX, harmonised monthly unemployment rate, countries with at least 20 years | next month's change in the rate | regression panel |
| T03 | GDP growth | OECD SDMX quarterly national accounts, real GDP, countries with at least 25 years | next quarter's real growth | regression panel |
| T04 | Exchange rates | Federal Reserve H.10 via Kaggle `brunotly/foreign-exchange-rates-per-dollar-20002019`; BIS if longer | next month's log return of each currency against the dollar | regression panel |
| T05 | Exchange-rate volatility | the same daily data | next month's log realised volatility of each currency | regression panel |
| T06 | Commodities | World Bank Pink Sheet (Kaggle mirror or World Bank file), commodities with a full monthly history | next month's log price change | regression panel |
| T07 | Interest rates | Treasury yields (Kaggle `guillemservera/us-treasury-yields-daily`) and the federal funds rate (`federalreserve/interest-rates`), already in the repository | next month's change in each maturity's yield | regression panel |
| T08 | Monetary policy | federal funds target changes (same file) and FOMC meeting dates | direction of the next target change (cut, hold, hike) | classification |
| T09 | Financial crisis | Jordà-Schularick-Taylor R6 crisis dates; Laeven-Valencia dates if the owner fetches the file | start of a systemic banking crisis within the next two years | classification, annual panel |
| T10 | Sovereign debt | Jordà-Schularick-Taylor R6 public debt to GDP | next year's change in debt to GDP | regression, annual panel |
| T11 | Credit risk | Kaggle `uciml/default-of-credit-card-clients-dataset` (UCI) | default in the next month | classification, cross-section |
| T12 | Liquidity risk | Pástor-Stambaugh aggregate liquidity (monthly) | next month's aggregate liquidity | regression, single series |
| T13 | Systemic risk | FDIC failed-bank list (Kaggle `fdic/bank-failures`, updated from the FDIC if newer) | number of US bank failures next quarter | count regression, single series |
| T14 | Consumer behaviour | Census monthly retail trade (`eits/mrts`), major categories | next month's log change in sales of each category | regression panel |
| T15 | Economic sentiment | Kaggle `sbhatti/financial-sentiment-analysis` (FiQA + Financial PhraseBank) | sentiment class of a sentence | text classification |
| T16 | Portfolio risk | the 15 daily portfolio series of the second arena | next day's 1% and 5% value at risk | quantile regression panel |
| T17 | Asset allocation | the same 15 portfolios, monthly | realised utility of a mean-variance allocation built from each model's forecasts | decision evaluation |
| T18 | Regime detection | NBER recession months (`recessionnet/labels.py`) and the macro backbone already in use | recession in the current month (nowcast) | classification |
| T19 | Capital flows | IMF SDMX balance of payments, portfolio and direct investment flows in % of GDP, quarterly | next quarter's net flow | regression panel; **runs only if the data check of section 4 finds at least 10 countries with 15 years** |
| T20 | Stochastic forecasting | no new data | CRPS, interval coverage and quantile loss of every regression model on every panel above and on N1 to N3 | scoring task |

**Excluded:** macroeconomic scenario analysis. A scenario has no observed outcome, so no model can be chosen for it
from data.

**Exceptions to the split rule.** T11 has no time order: a stratified random 60/20/20 split with seed 0. T15 uses the
same stratified split, after removing exact duplicate sentences across parts. T09 and T10 are annual with few
events: the split is by year, with every country's same years in the same part.

## 3. Models

The second arena's models and training code are reused unchanged, with the same search (Optuna TPE, seed 100,
30 draws, at most 150 epochs, patience 15) and five refit seeds.

- **Regression panels and single series:** basic rules (persistence, historical mean, seasonal naive where the
  frequency has seasons), econometric models that apply (AR, ARIMA, ETS; GARCH-family for T05 and T16), the 11
  classical machine-learning models, the 3 compressed models, the 22 deep networks, the 6 hybrids with their 4
  controls each, and the 2 quantum-only models. Models that cannot read the panel's shape are left out with the
  reason in the manifest.
- **Classification (T08, T09, T11, T18):** base rate, logit, probit, the classical machine-learning models, the deep
  networks that accept the input (sequence models only where there is a sequence), the hybrids and their controls,
  the quantum-only models.
- **Count (T13):** historical mean, Poisson and negative binomial regression, the machine-learning models with a
  Poisson loss where available, and the deep networks.
- **Text (T15):** majority class; TF-IDF with logistic regression, linear SVM and gradient boosting; a CNN, a BiLSTM
  and a small transformer trained from scratch; a hybrid with a circuit layer and its classical-layer control. No
  pretrained language model is downloaded (that would bring outside weights in); this is a stated limit.
- **Quantile (T16):** historical simulation, filtered historical simulation with GARCH, quantile regression, the
  machine-learning models with a quantile loss, and the deep networks with a pinball loss.

## 4. Data rules

Each source is downloaded once. Its SHA-256, licence, address and download date go into a manifest committed with the
build code. Building a panel checks for gaps, duplicates and look-ahead (a feature may only use values published by
the forecast date; where publication lags are known, they are applied; real-time vintages are not available and that
is a stated limit). The data are inspected only up to the end of the validation part until champions are committed.

## 5. Losses and decisions

Regression: squared error divided by the series' training variance, averaged over series per target date (as in the
second arena). Classification: Brier score, with F1, recall, MCC, ROC-AUC and PR-AUC reported. Count: Poisson
deviance. Quantile: pinball loss at 1% and 5%, with Kupiec and Christoffersen coverage tests reported. T17: mean
realised utility (risk aversion 5, transaction cost 10 basis points per unit of turnover), Sharpe ratio and maximum
drawdown reported.

For each panel: the champion is the lowest validation loss over every family, committed before any test
prediction; it is compared with the panel's best basic rule (paired moving-block bootstrap, block one year of
periods, 20,000 resamples, seed 0; plain bootstrap for T11 and T15). Status follows [PROTOCOL.md](PROTOCOL.md)
section 5.

## 6. Hypotheses

Per panel, written now:

- **TD** (deep against classical): the best deep model by validation against the best classical model by
  validation (basic rules and econometric and machine-learning models), test loss difference.
- **TH** (circuit): the hybrid with the lowest validation loss against the same network with a classical layer in
  place of the circuit.

Holm's correction runs over all TD comparisons together and over all TH comparisons together. Decisions: better,
worse, equivalent (90% interval within ±2% of the reference's loss) or inconclusive, as in the second arena.
Expectation, written before any data: on most panels TD is inconclusive and TH is equivalent or worse; deep models
are more likely to win on T05, T15 and T16, where the inputs are many and non-linear.

## 7. Order and compute

Nothing in this protocol is fitted while the Track L search runs. Data download and panel building are light and may
run before. Searches run after Track L ends, panel by panel, with the same worker limits. If compute runs out, the
panels already finished are reported and the rest are listed as not run.

## Amendments

| Date | Change | Why | Results seen before the change |
|---|---|---|---|
| | | | |
