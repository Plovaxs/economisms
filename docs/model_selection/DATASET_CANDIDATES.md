# Datasets for the 20 tasks without a benchmark: candidates

Research evidence only; the repository's research-only NO-GO status is unchanged.

Written on 2026-12-19, **before any of these files was downloaded or read**. A candidate becomes a benchmark
only after a protocol for it is committed (the same rule as the second arena: rules first, then data, then
models). "Checked" means the address answered on 2026-12-19 and, for Kaggle, the licence and date were read from
the dataset page itself; contents have not been opened.

Kaggle comes first where Kaggle has a long, licensed series. Where it does not (long monthly unemployment, GDP,
PPI), the source agency's own public API is named, because a short or stale copy would make the comparison weak.

## Proposed new panels

| # | Task(s) | Source | Licence | Frequency, span (as listed) | Target | Checked |
|---|---|---|---|---|---|---|
| P1 | PPI forecasting | BLS public API, PPI final demand (`WPUFD4`) and all commodities (`WPU00000000`) | US public domain | monthly; final demand from 2009, all commodities much longer | next month's PPI inflation | API answered |
| P2 | Unemployment forecasting | OECD SDMX API, harmonised monthly unemployment (`DSD_LFS@DF_IALFS_UNE_M`) | OECD terms (free reuse with attribution) | monthly, about 30 countries | next month's change in the rate | API answered |
| P3 | GDP growth forecasting | OECD SDMX API, quarterly national accounts | OECD terms | quarterly, many countries | next quarter's real growth | not yet queried |
| P4 | Exchange rate forecasting | Kaggle `brunotly/foreign-exchange-rates-per-dollar-20002019` (Federal Reserve H.10) | CC0 | daily, 2000 to 2019, about 22 currencies | next month's return and realised volatility | page read |
| P5 | Commodity price forecasting | Kaggle `danielaijdkx/world-commodity-prices-monthly-pink-sheet` (World Bank Pink Sheet) | CC BY 4.0 | monthly, 1960 to now, 71 commodities; updated 2026-12-12 | next month's log price change | page read |
| P6 | Financial crisis, sovereign debt, systemic risk | Jordà-Schularick-Taylor Macrohistory Database, release 6 (`JSTdatasetR6.dta`, macrohistory.net) | free for non-commercial research | annual, 1870 onward, 17 or 18 advanced economies; crisis dates and public debt | crisis start within the next 1 to 2 years | download link found |
| P6b | the same, alternative | Kaggle `chirin/africa-economic-banking-and-systemic-crisis-data` (derived from Reinhart et al.) | "Data files © Original Authors" (unclear) | annual, 13 African countries | banking, systemic and sovereign crisis flags | page read |
| P7 | Credit risk prediction | Kaggle `uciml/default-of-credit-card-clients-dataset` (UCI, Taiwan 2005) | CC0 | cross-section, 30,000 clients | default next month | page read |
| P8 | Economic sentiment analysis | Kaggle `sbhatti/financial-sentiment-analysis` (FiQA + Financial PhraseBank) | CC0 | about 5,800 labelled sentences | sentiment class | page read |
| P8b | the same, alternative | Kaggle `ankurzing/sentiment-analysis-for-financial-news` (Financial PhraseBank) | CC BY-NC-SA 4.0 | labelled headlines | sentiment class | page read |
| P9 | Consumer behaviour | University of Michigan consumer sentiment index (`tbmics.csv`) | free download; terms to be read | monthly | next month's index change | file answered |
| P10 | Interest rates, monetary policy | Kaggle `federalreserve/interest-rates` and `guillemservera/us-treasury-yields-daily` (already in the repository) | CC0; CC BY-NC 4.0 | monthly 1954 to 2017; daily from 1990 | next month's change in the federal funds rate and the 10-year yield | already used (PR-197, PR-200) |
| P11 | Portfolio risk (VaR, ES) | the 15 daily portfolio series already used for N2 and N3 | as recorded in the arena's data manifest | daily | next day's 1% and 5% VaR and ES, scored by quantile loss and coverage tests | in the repository |
| P12 | Asset allocation | the same 15 portfolios | as above | monthly | allocation from each model's forecasts, scored by Sharpe ratio, drawdown and turnover after costs | in the repository |
| P13 | Economic regime detection | NBER recession dates (already in `recessionnet/labels.py`) with the macro backbone | as recorded | monthly | recession regime now (nowcast), unsupervised and supervised models | in the repository |
| P14 | Liquidity risk | Kaggle `henryhan117/sp-500-historical-data` (has volume; already used) | ODbL | daily, 1927 to 2020 | next month's Amihud illiquidity of the index | in the repository; weak proxy |
| P15 | Capital flow forecasting | World Bank API, net FDI inflows and portfolio flows, % of GDP | CC BY 4.0 | **annual** | next year's flow | API answered for another indicator; annual data make this weak |

**Stochastic forecasting** needs no new data: it becomes a task scored by CRPS, interval coverage and quantile
loss over every regression panel. **Macroeconomic scenario analysis** stays out: a scenario has no observed
outcome to score, so no model can be chosen for it from data.

## What this would cost

Each panel would get the second arena's treatment: basic rules, econometric models where they apply, the
classical machine-learning models, the deep networks, the hybrids with their controls, the quantum-only models,
30 search draws (track B), five seeds, block-bootstrap comparisons with Holm. Text (P8) and the cross-section
(P7) need their own model lists (no ARIMA; text encoders), written in their protocol. The main study's 7 problems
took about 14 hours of search on 14 workers; 15 new panels are likely to take several days. **None of it should run
while Track L is running**, because both would compete for the same 20 threads.

## Order proposed

1. Write and commit the protocol for the new panels (models per panel, splits, losses, hypotheses).
2. Download each source once, record SHA-256 and the licence, build the problems, and check them for gaps and
   look-ahead, all without reading test windows.
3. After Track L ends: search, fix champions from validation and commit them, evaluate, add a version of the
   assignments that covers the new tasks, and update the matrix and the model taxonomy.

## Kaggle search, 2026-12-19 (metadata only, nothing downloaded)

57 searches (about three per task, two pages of 20 each, sorted by votes) returned **1,567 distinct datasets**.
A dataset counted as *relevant* if its title or subtitle names the task's subject, and as *usable* if it also has
a named licence, a Kaggle usability rating of at least 0.7 and at least 200 downloads. This screen is mechanical:
it let through, for example, a 15.7 GB collection of quantum circuits under "credit risk" (matched on "default"),
so every shortlisted dataset was also read by hand. Totals per task:
[results/kaggle_search_2026-12-19.json](results/kaggle_search_2026-12-19.json).

| Result | Datasets | Size (compressed, as Kaggle lists it) |
|---|---|---|
| everything the searches returned | 1,567 | 419.5 GB |
| relevant and usable (mechanical screen) | 368 | 33.5 GB, of which 15.7 GB is the one irrelevant circuit collection |
| shortlist read by hand | 25 | **2.3 GB** |

Thin on Kaggle: capital flows (only single-country FDI files), sovereign debt (one usable file), regime detection
(the recession backbone already in use), liquidity (crypto order books, not an economy), stochastic forecasting and
scenario analysis (nothing usable). For these, the agency and JST sources above stay the better choice.

**Storage.** Unpacked CSV is usually two to five times the compressed size, so the shortlist is about 5 to 12 GB on
disk. The second arena's whole working directory, after 339 searches and 362 evaluations, is 112 MB, and its
recorded results 29 MB. Fifteen more panels of that kind would add well under 10 GB. The machine has **573 GB
free** of 915 GB. An external drive is not needed for the data; it is worth having as a second copy of the
backups.

## Beyond Kaggle: sources found on the open web, 2026-12-19

Found by web search and checked by requesting each address (status shown); nothing was opened or used. These fill
the tasks that Kaggle covers thinly.

| Task | Source | What it adds | Access on 2026-12-19 |
|---|---|---|---|
| Financial crisis | Laeven and Valencia, Systemic Banking Crises Database, 1970-2025 (IMF WP 2026/094) | 164 dated systemic banking crises, many countries; the standard crisis labels | IMF file refused automated download (403); fetched by the owner 2026-12-19, Table A1 extracted (164 episodes) |
| Sovereign debt | Bank of Canada / Bank of England Sovereign Default Database (2024 edition, annual) | value of sovereign debt in default by country; most countries 1990-2023 per its methodology paper | refused automated download (403); a person can fetch it |
| Liquidity risk | Pástor-Stambaugh aggregate liquidity, monthly 1962-2025 (Wharton text file) | a recognised market-liquidity measure, replacing the weak Amihud proxy | answered (200) |
| Monetary policy | Romer-Romer shocks updated by Wieland and Yang (openICPSR 135741) | identified policy shocks to 2007 | openICPSR asks for a login (403) |
| Sentiment, uncertainty | Economic Policy Uncertainty indices (policyuncertainty.com, CC BY 4.0) | monthly text-based uncertainty for the US and about 20 countries | answered (200) |
| Consumer behaviour | Census Bureau monthly retail trade API (`eits/mrts`) | official monthly US retail sales by category | answered (200) |
| Stochastic forecasting | Survey of Professional Forecasters probability forecasts (Philadelphia Fed) | professional density forecasts to score models against | answered (200) |
| Scenario analysis | Federal Reserve stress-test scenarios with their historical variables (DFAST archive) | scenario paths; still no observed outcome to score a model on | answered (200) |
| Exchange rates, credit gaps | BIS data portal bulk downloads (exchange rates, credit to the non-financial sector) | long, consistent cross-country series | answered (200) |
| Capital flows, PPI, GDP | IMF SDMX API (balance of payments, prices, national accounts) | quarterly flows by country | answered (200) |
| GDP growth | Penn World Table (Groningen) | annual real GDP for 180+ countries since 1950 | answered (200) |

Not usable: FRED and ALFRED stay unreachable from this machine; V-Lab SRISK and Freddie Mac loan-level data need
an account and restrict reuse; econdb asks for a key.
