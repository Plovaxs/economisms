# Thesis tables that need no test result (generated)

Written by `python -m prometheus.selection.thesisfigures` from the panel manifests, the Track T plan and the Track L selection files (validation losses only). Do not edit by hand. Figures are in `docs/thesis/figures/`; the plan of all figures and tables is `FIGURE_PLAN.md`.

## T1. Panels

| Panel | Target | Freq. | Series | Channels | Train | Validation | Test | Source files |
|---|---|---|---|---|---|---|---|---|
| T01 | PPI, next month's log change, all commodities and major groups (BLS) | M | 15 | 19 | 8073 | 3945 | 3945 | bls_ppi_groups.json, kaggle_pink_sheet_monthly.zip |
| T02 | Unemployment, next month's change in the rate, OECD countries with 20 years | M | 21 | 8 | 3824 | 3402 | 3345 | oecd_qna_real_growth.csv, oecd_unemployment_monthly.csv |
| T03 | Real GDP growth, next quarter, OECD countries with 25 years | Q | 25 | 5 | 3134 | 1475 | 1474 | oecd_qna_real_growth.csv, oecd_unemployment_monthly.csv |
| T04 | Exchange rates, next month's log change of units per US dollar (H.10) | M | 21 | 8 | 2415 | 777 | 798 | kaggle_fx_per_dollar_2000_2019.zip, oecd_cpi_monthly_to_2020.csv, oecd_short_rates_monthly_to_2020.csv |
| T05 | Exchange-rate volatility, next month's log realised volatility (H.10, daily) | M | 21 | 8 | 2360 | 793 | 829 | kaggle_fx_per_dollar_2000_2019.zip, oecd_cpi_monthly_to_2020.csv, oecd_short_rates_monthly_to_2020.csv |
| T06 | Commodities, next month's log change of the average price (World Bank Pink Sheet) | M | 46 | 8 | 20838 | 6900 | 6900 | kaggle_pink_sheet_monthly.zip |
| T07 | US Treasury constant-maturity yields, next month's change of the month-end yield (Federal Reserve H.15) | M | 10 | 10 | 3415 | 1387 | 1480 | bls_cpi_u_nsa_1913_2025.json, frb_gsw_zero_coupon_daily.csv, frb_h15_release.zip, oecd_unemployment_monthly.csv |
| T08_cut | US monetary policy: does the intended federal funds rate fall next month (Federal Reserve) | M | 1 | 12 | 241 | 79 | 79 | bls_cpi_u_nsa_1913_2025.json, frb_fomc_calendars_recent.htm, frb_fomc_historical_pages.zip, frb_fomc_target_changes_archive.htm, frb_fomc_target_changes_recent.htm, frb_h15_release.zip, oecd_unemployment_monthly.csv |
| T08_hike | US monetary policy: does the intended federal funds rate rise next month (Federal Reserve) | M | 1 | 12 | 241 | 79 | 79 | bls_cpi_u_nsa_1913_2025.json, frb_fomc_calendars_recent.htm, frb_fomc_historical_pages.zip, frb_fomc_target_changes_archive.htm, frb_fomc_target_changes_recent.htm, frb_h15_release.zip, oecd_unemployment_monthly.csv |
| T09 | Systemic banking crisis starting within two years (JST R6 crisis dates) | A | 18 | 18 | 1470 | 486 | 486 | jst_macrohistory_r6.dta |
| T09_lv | Systemic banking crisis starting within two years (Laeven-Valencia 2026 dates, from 1970) | A | 18 | 18 | 522 | 162 | 162 | jst_macrohistory_r6.dta, laeven_valencia_2026_table_a1.csv |
| T10 | Next year's change in public debt to GDP (JST R6) | A | 18 | 13 | 1342 | 482 | 483 | jst_macrohistory_r6.dta |
| T11 | Credit-card default next month (UCI, Taiwan 2005) | M | 1 | 16 | 18000 | 6000 | 6000 | kaggle_credit_card_default.zip |
| T12 | Aggregate stock market liquidity (Pastor-Stambaugh), next month | M | 1 | 6 | 428 | 142 | 142 | pastor_stambaugh_liquidity.txt |
| T13 | US bank failures, next quarter's count (FDIC BankFind, failures only) | Q | 1 | 7 | 211 | 69 | 69 | fdic_failures_1934_present.json, frb_h15_release.zip, oecd_unemployment_monthly.csv |
| T14 | US retail sales by kind of business, next month's log change (Census MRTS, not adjusted) | M | 13 | 10 | 2704 | 884 | 884 | census_mrts_1992_present.xlsx, frb_h15_release.zip, oecd_unemployment_monthly.csv |
| T15 | Sentiment class of a financial sentence (FiQA + Financial PhraseBank) | - | - | 7 | 2885 | 961 | 962 | kaggle_financial_sentiment.zip, loughran_mcdonald_master_dictionary_1993_2025.csv |
| T16 | Next day's 1% and 5% value at risk, 15 portfolios (daily) | D | 15 | 7 | 80535 | 26811 | 26784 | french_daily_total_returns.csv |
| T17 | Allocation: a decision layer over the N2 and N3 forecasts | - | - | - | 90 | 96 | 189 | french_daily_total_returns.csv |
| T18 | US recession next month (NBER business-cycle dates) | M | 1 | 12 | 439 | 145 | 145 | frb_h15_release.zip, oecd_unemployment_monthly.csv |
| T19 | Capital flows, next quarter's net direct and portfolio investment, percent of GDP (IMF) | Q | 148 | 9 | 7370 | 3082 | 2840 | imf_bop_direct_portfolio_quarterly.csv, imf_er_per_dollar_quarterly.csv, imf_qnea_gdp_domestic_quarterly.csv |

## F2 (source). Timing of information

| Panel | Timing of information |
|---|---|
| T01 | all PPI series of a month come out in the same release; the forecast for month t+1 is made when month t is published; commodity prices (T06's commodities) enter lagged one month: at month t the inputs are month t-1's mean log price changes |
| T02 | the forecast for month t+1 is made when month t's rate is published; a quarter's GDP growth is used from 3 months after the quarter ends |
| T03 | the forecast for quarter q+1 is made when quarter q's GDP is published; the unemployment rates of quarter q's three months are out by then |
| T04 | the forecast for month t+1 is made at the end of month t, when its daily rates are known; a month's consumer prices are used from the next month (published during it); a month's mean 3-month rate is used in that month |
| T05 | the forecast for month t+1 is made at the end of month t, when its daily rates are known; a month's realised volatility needs 15 daily returns |
| T06 | every Pink Sheet price of a month comes out in the same release (early in the next month); the forecast for month t+1 is made when month t is published; commodities kept: a positive price in every month of the file (a survivorship choice fixed by the protocol's 'full monthly history') |
| T07 | yields, the funds rate and the GSW curve of a month are known at its end, when the forecast for the next month is made; CPI and unemployment of a month are published in the next month: the forecast made at the end of month t reads month t-1's; CPI is held to December 2025 (whole years, so no month of the confirmatory protocol's prospective CPI window is fetched); later months have taylor_known = 0; every source stops at the last whole month before its download; the 30-year yield is missing from 2002-02 to 2006-01, when Treasury computed no 30-year constant maturity (the archive's values there are estimates) |
| T08_cut | a change of the intended rate is known on its day; the forecast for month t+1 is made at the end of month t; the meeting schedule is taken as known one month ahead (the Committee publishes it for the year ahead); unscheduled meetings, calls and notation votes are not in it; CPI and unemployment of a month are read in the next month; CPI is held to December 2025, so later months have macro_known = 0; the intended rate is published from 1990: months before the first listed change are not used |
| T08_hike | a change of the intended rate is known on its day; the forecast for month t+1 is made at the end of month t; the meeting schedule is taken as known one month ahead (the Committee publishes it for the year ahead); unscheduled meetings, calls and notation votes are not in it; CPI and unemployment of a month are read in the next month; CPI is held to December 2025, so later months have macro_known = 0; the intended rate is published from 1990: months before the first listed change are not used |
| T09 | a year's values are treated as known when the next year is forecast (national accounts are published early in the next year; JST is a revised vintage, not real time); the target at decision year t is a crisis start in t + 1 or t + 2; the basic rules read the label one year late (a start in t + 1 is known only at the end of t + 1); the split is by year: every country's same years fall in the same part; the global credit input is the mean of the same year's values across countries |
| T09_lv | a year's values are treated as known when the next year is forecast (national accounts are published early in the next year; JST is a revised vintage, not real time); the target at decision year t is a crisis start in t + 1 or t + 2; the basic rules read the label one year late (a start in t + 1 is known only at the end of t + 1); the split is by year: every country's same years fall in the same part; the global credit input is the mean of the same year's values across countries; labels exist from 1970; the inputs (crisis history included) are JST's |
| T10 | a year's values are treated as known when the next year is forecast (national accounts are published early in the next year; JST is a revised vintage); the split is by year: every country's same years fall in the same part; war years are kept: debt to GDP moves most then, and the protocol drops no period |
| T11 | a cross-section: every holder's window is April-September 2005 and the label is October 2005, so no input can postdate the label; the base rate is the training part's default rate |
| T12 | the series is a research update published once a year; the forecast is made as if month t were known at its end (a stated limit) |
| T13 | a quarter's failures are known at its end, when the next quarter is forecast; the term spread is the quarter's last month-end; the Sahm indicator is computed from unemployment published by the quarter's end (its second month); the last quarter used is the last whole quarter before the download; a count: scored as a regression until the arena has a count kind (Poisson deviance then) |
| T14 | every kind of business of a month comes out in the same release, about two weeks after the month; the forecast for month t+1 is made then, when month t's US unemployment rate is already out; the workbook holds the latest revision of every month; real-time vintages are not available (a stated limit) |
| T15 | no time order: duplicates removed before a stratified random split, so no sentence is in two parts; no pretrained language model is used (protocol section 3) |
| T16 | a day's return is known at its close, when the next day is forecast; the panel starts on 1990-07-02, the regions' first day; the first sample follows 250 days of history (historical simulation); no S&P 500 file and no confirmatory data are read |
| T18 | rates of a month are known at its end; unemployment is last month's; the basic rules read the NBER label of 24 months earlier: peaks have been announced up to 12 months, troughs up to 21 months after the fact; labels end 12 months before the data do: a month counts as expansion only once that long has passed without an announced peak; the Markov-switching probability is refitted each January on unemployment changes published by then, and filtered forward with those parameters; the panel starts in 1962-01, the first month of the 10-year yield |
| T19 | target quarters start at 1995-01 (the IMF quarterly GDP of most countries starts in 1995); a quarter's balance of payments, GDP and mean exchange rate are used together; the forecast for quarter q+1 is made when quarter q's balance of payments is published (about three months after it ends), when its GDP is already out; net flow = net acquisition of assets less net incurrence of liabilities (IMF BPM6); euro-area members: legacy rate divided by the irrevocable conversion rate before adoption, the euro area's rate after (their GDP is reported in euro throughout) |

## T2. Models fitted per panel in Track T

| Panel | reference | econometric | regime | univariate | count | quantile | text | ml | compressed | deep | deep_count | deep_quantile | hybrid | quantum | Jobs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T01 | 1 |  | 3 | 3 |  |  |  | 11 | 3 | 22 |  |  | 6 | 2 | 51 |
| T02 | 1 |  | 3 | 3 |  |  |  | 11 | 3 | 22 |  |  | 6 | 2 | 51 |
| T03 | 1 |  | 3 | 3 |  |  |  | 11 | 3 | 22 |  |  | 6 | 2 | 51 |
| T04 | 1 |  | 3 | 3 |  |  |  | 11 | 3 | 22 |  |  | 6 | 2 | 51 |
| T05 | 1 |  | 3 | 3 |  |  |  | 11 | 3 | 22 |  |  | 6 | 2 | 51 |
| T06 | 1 |  | 3 | 3 |  |  |  | 11 | 3 | 22 |  |  | 6 | 2 | 51 |
| T07 | 1 |  | 3 | 3 |  |  |  | 11 | 3 | 22 |  |  | 6 | 2 | 51 |
| T08_cut | 1 | 2 |  |  |  |  |  | 11 | 3 | 19 |  |  | 6 | 2 | 44 |
| T08_hike | 1 | 2 |  |  |  |  |  | 11 | 3 | 19 |  |  | 6 | 2 | 44 |
| T09 | 1 | 2 |  |  |  |  |  | 11 | 3 | 19 |  |  | 6 | 2 | 44 |
| T09_lv | 1 | 2 |  |  |  |  |  | 11 | 3 | 19 |  |  | 6 | 2 | 44 |
| T10 | 1 |  | 3 | 3 |  |  |  | 11 | 3 | 22 |  |  | 6 | 2 | 51 |
| T11 | 1 | 2 |  |  |  |  |  | 11 | 3 | 19 |  |  | 6 | 2 | 44 |
| T12 | 1 |  | 3 | 3 |  |  |  | 11 | 3 | 22 |  |  | 6 | 2 | 51 |
| T13 | 1 |  |  |  | 3 |  |  |  |  |  | 27 |  |  |  | 31 |
| T14 | 1 |  | 3 | 3 |  |  |  | 11 | 3 | 22 |  |  | 6 | 2 | 51 |
| T15 |  |  |  |  |  |  | 8 |  |  |  |  |  |  |  | 8 |
| T16 |  |  |  |  |  | 4 |  |  |  |  |  | 54 |  |  | 58 |
| T18 | 1 | 2 |  |  |  |  |  | 11 | 3 | 19 |  |  | 6 | 2 | 44 |
| T19 | 1 |  | 3 | 3 |  |  |  | 11 | 3 | 22 |  |  | 6 | 2 | 51 |
| all | 18 | 12 | 33 | 33 | 3 | 4 | 8 | 187 | 51 | 356 | 27 | 54 | 102 | 34 | 922 |

Left out of the plan: T17: an evaluation of N2 and N3 forecasts through the allocation rule, not a search; garch family for T05: the panel holds monthly realised volatility, not daily returns (Problem.daily is empty); the HAR theory model is its volatility model.

## T5 (Track L search). Compute by family

| Family | Trials | Processor-hours |
|---|---|---|
| Classical on 4 components | 2700 | 7 |
| Deep learning | 19800 | 1,472 |
| Hybrid | 5400 | 380 |
| Classical ML | 99000 | 167 |
| Quantum only | 1800 | 43 |
| all | 128700 | 2,069 |

Each trial ran on one processor thread. The trials replayed from track B are counted with their recorded times. Track T and the Track L evaluation are added when they have run.
