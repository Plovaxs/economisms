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

## 8. Economic structure as inputs (added before any panel was built)

The owner asked that the models learn from economic theory, across branches of economics, for every task. That is
done in three ways, each one measured rather than assumed to help (Findings 12 and 14 of this repository found
that more inputs often hurt).

**8.1 Theory-derived inputs (E-features).** Each panel gets, beside its raw lags (R-features), inputs that a
branch of economics says should carry information. Every one is computed only from values published by the
forecast date, and only from training-part statistics where a statistic is needed (for example a filter's
trend is one-sided).

| Panel | Branch | E-features |
|---|---|---|
| T01 PPI | price theory, input-output | the all-commodities index's own momentum and its gap to a 12-month mean; upstream groups (farm, fuels, metals) leading downstream ones; commodity prices from T06 lagged one month |
| T02 unemployment | labour economics | Okun's law (lagged GDP growth from T03 where the country has it); unemployment gap to a one-sided HP trend; Sahm-rule indicator; seasonal terms |
| T03 GDP | macroeconomics, business cycles | lagged growth, its four-quarter mean, the unemployment change from T02, the term spread where the country has one in the sources, a one-sided output-gap estimate |
| T04, T05 FX | international finance | uncovered interest parity and carry (where short rates are in the sources), purchasing power parity deviation from relative CPI where available, 1-, 3- and 12-month momentum, the dollar's broad move (cross-sectional mean); HAR terms (daily, weekly, monthly volatility) for T05 |
| T06 commodities | resource economics | futures-free carry proxy (own momentum), cross-commodity group means, the dollar's move from T04, 12-month mean reversion |
| T07 rates | term-structure theory, monetary economics | level, slope and curvature (Nelson-Siegel-style principal components of the curve), a Taylor-rule gap from inflation and unemployment where available, the expectations-hypothesis forward spread |
| T08 policy | monetary economics | Taylor-rule gap, inflation and unemployment changes since the last meeting, the term spread, the previous decision |
| T09 crisis | financial economics, macro-finance | credit growth and the credit-to-GDP gap (Schularick-Taylor), house-price growth, current account, public debt, real interest rate, global credit boom (cross-country mean) |
| T10 sovereign | public finance | debt dynamics: interest rate minus growth (r − g) times debt plus the primary balance where available; inflation; banking crisis indicator |
| T11 credit | microeconomics of credit, behavioural finance | utilisation ratio, payment-to-bill ratios, repayment-delay persistence, months in arrears trend |
| T12 liquidity | market microstructure | lagged liquidity, market return and volatility from N2 and N3's sources, its own HAR-style terms |
| T13 systemic | banking theory | lagged failure counts, the term spread, recession indicator, credit growth where available |
| T14 consumer | consumption theory | permanent-income proxy (12-month mean growth), seasonal terms, unemployment change (US, T02), the policy rate change (T07) |
| T15 sentiment | economic language | lexicon counts from the Loughran-McDonald finance word classes if the list can be obtained under its licence; otherwise none (text models read the words directly) |
| T16 VaR | financial econometrics | GARCH and HAR volatility forecasts as inputs, leverage term (negative returns), realised semivariance |
| T17 allocation | portfolio theory | each model's own return and risk forecasts; the decision layer is mean-variance |
| T18 regime | business-cycle theory | yield-curve inversion, Sahm rule, credit spread, a Markov-switching filtered probability (one-sided) as an input |

Inputs that need a source not in the manifest (for example short interest rates for UIP) are downloaded under the same
rules and added to the manifest; if a source cannot be had, the input is left out and the panel's manifest says so.

**8.2 Theory models as competitors.** Each panel's econometric family is widened with the theory's own model where
one exists: Phillips-curve regression (T01), Okun regression (T02), random walk and UIP regression (T04, the
Meese-Rogoff benchmark), Taylor rule (T07, T08), Schularick-Taylor credit logit (T09), debt-dynamics identity (T10),
Markov-switching model (T18), GARCH and HAR (T05, T16). They go through the same selection as every other model.

**8.3 The ablation that tests it.** Searches use R + E inputs. After champions are fixed, the best model of every
family is refitted with **R-features only**, with its chosen settings and the same five seeds, and the two are
compared on the test window (hypothesis **TE**: E-features lower the loss). Holm's correction runs over all TE
comparisons. A panel where E-features do not help is reported as such.

## Amendments

| Date | Change | Why | Results seen before the change |
|---|---|---|---|
| 2026-12-19 | Section 8 added: theory-derived inputs, theory models and the TE ablation | the owner asked that models learn from economic theory | the raw files had been downloaded and their structure checked (column names, zip contents, row counts per BLS series); no values had been read and no panel built |
| 2026-12-19 | T09: the Laeven-Valencia (2026) crisis list is used as a second label set, beside JST R6. Episodes come from Table A1 of the paper (164, the paper's own count, borderline cases included); start and end years are checked against the accompanying data file, and where they differ the data file is used (one case: Ghana, paper 2017-2021, data file 2015-2019, which also agrees with the paper's Tables 1 and A2). Primary label: all 164 episodes. Sensitivity: without the three borderline cases the text names (Nicaragua 2018, Vietnam 2022, Sri Lanka 2023). Two other start years differ between the paper's own tables (Angola: A1 2016, Tables 1 and A2 2015; Republic of Congo: A1 2017, Tables 1 and A2 2018); Table A1 is kept, and these two are reported | the owner supplied the file; the paper's tables disagree in three places, so the rule is written before any panel uses it | the crisis list itself (countries, dates, outcome columns) was read to extract and check it; no panel built, no model fitted, no JST values read |
| 2026-12-19 | Sources completed. T14: the Census API now refuses requests without a key, so the official workbook `mrtssales92-present.xlsx` is used (same series). T19: IMF BOP net direct and portfolio investment (net acquisition of assets less net incurrence of liabilities, USD, quarterly); the USD GDP series in IMF QNEA carry no observations, so GDP is taken in domestic currency and converted with the IMF period-average rate per dollar. Section 4's data check for T19 passes: 64 countries (plus one aggregate, dropped) have at least 60 quarters with both flows, GDP and the rate. T04/T05: OECD CPI and 3-month interbank rates, requested only up to 2020-12. T15: Loughran-McDonald master dictionary 1993-2025 (free for academic research) | the protocol named the sources, not every endpoint; the data check is the protocol's own condition for T19 | counts of countries, quarters and date ranges only; no value read, no panel built. One US CPI value for 2026-11 was seen in a reachability check and is disclosed in the confirmatory protocol's deviation log; it is outside every track T file |
| 2026-12-19 | Panel-building rules, fixed while building T01, T02, T03 and T12 and before any model was fitted. (1) A missing period is never filled (filling uses the value after it); samples whose window or target touches it are dropped. This keeps the United States in T02, whose October 2025 unemployment rate was not collected. (2) Panels are of countries: aggregates (EA, EU, G7, G20, OECD, OECDE, USMCA) are left out. (3) A series needs at least 3 years of training targets under the date split, because each series is standardised on its own training samples; shorter ones are left out and the split is recomputed (T02 keeps 21 of 37 countries, T03 25 of 45; every exclusion and its reason is in the panel's manifest). (4) An input from another source never removes a sample: where an entity lacks it, it is zero with an availability channel beside it. An input's own burn-in does remove samples, so samples are the same with and without the E inputs and the TE ablation only drops channels. (5) Publication timing: series of the same release are used in the same period; in a monthly panel a quarter's GDP is used from 3 months after the quarter ends. The look-ahead check rebuilds each panel from the data as published at three cut dates and requires every earlier row to be unchanged. (6) The gap of section 2 drops the first horizon of target dates from validation and from test. (7) T12 does not read the innovations column, which comes from a regression over the whole sample. The arena's daily file has no US market column, so the market inputs use the equal-weight mean of the 12 US industry portfolios. (8) T03 has no term spread (no long rates in the sources). T01 gets its T06 input when T06 is built, which changes no sample or split date. (9) The panels reach the models as the arena's `Problem` with track "N" (pre-specified), because the arena code cannot change while Track L runs | the protocol fixed the split and the inputs, not these mechanics; the first build showed the US gap, the aggregates and late-starting countries | entity codes, counts of series, samples and missing periods, and date ranges; no data value was read and no model was fitted |
| 2026-12-23 | Panel group 2 built (T04, T05, T06, T14, T19) and T01 rebuilt with its T06 input, before any model was fitted on them. (1) **T04/T05:** every H.10 column is in units per US dollar; daily rates become monthly series from each month's own days (month-end rate; realised volatility = sqrt of the sum of squared daily 100 x log returns, needing 15 returns; HAR terms from the month's last 5 returns and last return, scaled to 21 trading days, the last absolute return floored at 0.001%). The Hong Kong dollar is left out (a hard peg for the whole sample: the target is set by policy). The euro uses the euro area's (EA20) rate and prices. Carry = 3-month interbank rate minus the US rate, per month; the PPP gap = 100 x log real rate (latest published consumer prices, used from the month after) minus its 60-month mean; both are zero with an availability channel where the OECD files lack the country (listed per currency in the manifests). The dollar's broad move is the mean change over the panel's currencies. (2) **T06:** 46 commodities have a positive price in every month 1960-01 to 2026-11; month sine and cosine are R inputs as in T01 (prices are not adjusted); the dollar's move from T04 is left out, because the H.10 rates cover 2000-2019 only and would be missing from the whole training part (1964-2001). (3) **T01:** its commodity inputs are the mean log price changes of the T06 food (grains, oils and meals, other food, beverages), energy and base-metal groups, lagged one month, with one availability channel; samples and split dates are unchanged (checked against the recorded manifest). (4) **T14:** the not seasonally adjusted estimates are used, because the adjusted ones come from a two-sided seasonal filter re-estimated with later data; the 13 three-digit NAICS kinds; permanent-income proxies are the 12- and 36-month mean monthly growth; the policy-rate change waits for T07's source (it is added only if its dates cover T14's validation and test parts). (5) **T19:** one series per country and flow (net direct, net portfolio), in percent of the trailing four-quarter mean of GDP in dollars (domestic GDP divided by the period-average rate; euro members' legacy rates divided by the irrevocable conversion rates before adoption, the euro area's rate after; their GDP is in euro throughout, checked by ratios across adoption). Target quarters start in 1995-Q1, where most countries' IMF quarterly GDP starts: with the earliest quarters (from 1966, a few countries) the date split put training in 1966-2002 and kept 14 of the 64 countries of section 4's check; from 1995 it keeps 74 countries (148 series). Each series needs 15 years of quarters (section 4's own threshold). Section 8.1 names no E-inputs for T19, so these are fixed now from the capital-flow literature (push and pull factors, Forbes and Warnock 2012): the own four-quarter mean, the country's other flow (with availability), the cross-country median of the same flow (global push), four-quarter growth of GDP in dollars (pull), the four-quarter change of the rate per dollar, and quarter sine and cosine (flows and GDP are not adjusted) | the protocol fixed sources, targets and input families, not these mechanics; the T19 start was chosen after seeing that the first build kept 14 countries | column names, codes, row and date counts, which commodities have every month, whether each FX column's 2000 mean exceeds 1 (quoting direction), the ratio of legacy to euro rates and of GDP across euro adoption for five countries, and median absolute direct-investment flows in percent of GDP for nine countries over quarters up to 2008 (to check that BOP and GDP units agree; all inside the training part); one 1960 Pink Sheet index value was printed by a structure probe. No model was fitted and no validation or test value was read |
| 2026-12-24 | Sources for T07 and T08 replaced by the Federal Reserve Board's own publications: the whole H.15 release (`frb_h15_release.zip`: daily constant-maturity Treasury yields at 1 and 3 months to 30 years, starts 1962-1981 by maturity; the effective federal funds rate, daily from 1954), the Gürkaynak-Sack-Wright zero-coupon curve (`frb_gsw_zero_coupon_daily.csv`, daily from 1961, with its fitted Nelson-Siegel-Svensson parameters), the intended federal funds rate changes 1990 to now (`openmarket.htm`, `openmarket_archive.htm`), and FOMC meeting and conference-call dates (the yearly historical pages 1936-2020, bundled unparsed, and the current calendars page for 2021-2027). Home.treasury.gov's par curve was not taken: it holds the same yields from 1990 only. No intended rate exists before 1990 in these files, so T08's targets start where the published changes start (decided when its panel is built) | the two Kaggle files named in section 3 were never in the repository (only a monthly 10-year minus 3-month spread and a monthly Kaggle extract of `federalreserve/interest-rates` ending 2017-02 are, in `data_cache/`); the primary releases are daily, longer and current. The confirmatory protocol reserves no interest-rate series | series names, frequencies, first and last dates and observation counts of the H.15 series; the GSW header (column names), row count and first and last dates; the column headings, row counts and year labels of the two target-change pages; meeting and call headings counted per year (956 for 1936-2020). No rate, yield or decision value was read. No model was fitted |
| 2026-12-24 | T07 and T08 built, and T14 given its policy-rate input, before any model was fitted on them. (1) **Classification panels:** `assemble` takes `kind="classification"`; the target series holds 0 and 1, there is no target channel, and the basic rules read as the last outcome, the expanding and 12-month base rates and "never" (`zero`). (2) **T08 as two binary panels**, `T08_hike` and `T08_cut`, on the same months: the arena scores binary outcomes only (Brier score) and its code cannot change while Track L runs; hold is the month with neither, and the three-class Brier score is formed from the two probabilities afterwards (hold = 1 - hike - cut, clipped at zero and renormalised). Monthly, not per meeting: the target is the sign of the net intended-rate change during the month (inter-meeting moves count). Months before the first listed change (1990-07) are not used. A range of points ('75-100', December 2008) keeps its larger end and a range level its upper end. Inputs (section 8.1): Taylor gap, 3-month changes of inflation and unemployment (one availability channel for the three), the 10-year minus 3-month spread, the last decision (hike, cut, net change, level, months since the last change capped at 36), and whether a scheduled meeting decides next month (the schedule is taken as known one month ahead; unscheduled meetings, conference calls and notation votes are left out). (3) **T07:** month-end constant-maturity yields 3 months to 30 years (the 1-month bill starts in 2001 and has too few training years); target = next month's change in basis points; random walk (`zero`) among the basic rules. Inputs: GSW beta0-beta2 (level, slope, curvature) with an availability channel; the GSW forward-minus-zero spread at the yield's own maturity in whole years (at least 1), with availability; the Taylor gap with availability. The 30-year yield is missing from 2002-02 to 2006-01: Treasury computed no 30-year constant maturity from 2002-02-18 to 2006-02-09, and the H.15 archive's values there are estimates. (4) **Taylor gap** = average effective funds rate minus 2 + inflation + 0.5 (inflation - 2) - (unemployment - its trailing 10-year mean, at least 108 of 120 months known, so that the missing October 2025 rate does not blank ten years); inflation is the 12-month log change of CPI-U (NSA), last month's, like unemployment. **CPI** is fetched for whole years 1913-2025 (`bls_cpi_u_nsa_1913_2025.json`): the API takes years, and 2026 would reach into the confirmatory protocol's prospective CPI window (after 2026-10), so 2026 inputs have the availability channel at 0. (5) Every T07/T08 source stops at the last whole month before its download (2026-11). (6) **T14** gets the change of the average effective funds rate (H.15) with availability, as section 8.1 planned; samples and split dates are unchanged (2704/884/884). (7) Results: T07 10 maturities, train 1965-02..2002-02, validation 2002-04..2014-06, test from 2014-08, samples 3415/1387/1480; T08 train 1993-07..2013-07, validation 2013-09..2020-03, test 2020-05..2026-11, samples 241/79/79 (training positives: 31 hikes, 26 cuts); look-ahead problems 0 for all | the protocol fixed sources, targets and input families, not these mechanics; the arena's binary scoring forced the two-panel form; the 30-year treatment followed from Treasury's documented gap | series and column names, first and last dates, observation counts per year by status for the 30-year yield (all business days 2000-2007 carry an 'available' value), masked HTML structure of the target, calendar and meeting pages (digits replaced), the CPI file's month count and range, split dates, sample counts and training-part positives. No yield, rate, decision or price value was read. No model was fitted |
| 2026-12-24 | T13 and T18 built, before any model was fitted on them. (1) **T13 source:** the FDIC BankFind failures API (`fdic_failures_1934_present.json`, every failure and assistance transaction 1934-2026) replaces the Kaggle list, which stops in January 2017 and has far fewer FSLIC thrift failures (the protocol's "updated from the FDIC if newer"). Target: failures (transaction type FAILURE, not ASSISTANCE) in the next quarter, quarters with none counted as zero, up to the last whole quarter before the download (2026-Q3). The arena has no count kind while Track L runs, so T13 is a regression on the count; the Poisson deviance of section 5 is computed from its forecasts later. Basic rules: persistence, the historical (expanding) mean and the 4-quarter mean (no `zero`). Inputs (section 8.1): the count and log(1 + count), the 4-quarter mean, the 10-year minus 3-month bill spread at the quarter's last month end, and the Sahm indicator from unemployment published by the quarter's end as the recession indicator (NBER dates are known too late), each with availability; credit growth is omitted (no quarterly US credit series in the sources). (2) **T18:** next month's NBER state; no input reads a label. **Delayed labels:** `assemble(label_lag=24)` makes the basic rules read the label of 24 months earlier (troughs have been announced up to 21 months after the fact), and labels stop 12 months before the data end (2025-11), so that no month is called expansion before a peak could have been announced. Starts 1962-01 (the 10-year yield). Inputs: R = last month's unemployment change, the funds-rate and 10-year changes, with availability; E (section 8.1) = term spread (10-year minus 3-month bill) and inversion, Sahm indicator, a credit spread (3-month financial commercial paper minus the bill: the discontinued 'placed directly' series to 1996, AA-rated from 1997; H.15 no longer has Moody's yields), and the filtered high-variance-regime probability of a two-regime MS-AR(1) on unemployment changes (`selection.regimes`), refitted each January on the data published by then, with availability. (3) Results: T13 train 1939-Q1..1991-Q3, validation 1992-Q1..2009-Q1, test 2009-Q3..2026-Q3, samples 211/69/69; T18 train 1965-01..2001-07, validation 2001-09..2013-09, test 2013-11..2025-11, samples 439/145/145, 61 recession months in training; look-ahead problems 0 | the protocol fixed sources, targets and input families, not these mechanics; the label delays follow the announcement record in `recessionnet/labels.py` | the API's field names, transaction-type and fund counts, date formats and first and last years; H.15 series names and ranges; split dates, sample counts and training-part positives. No failure count, rate or label sequence was read beyond these. No model was fitted |
