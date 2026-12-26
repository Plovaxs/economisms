# Thesis tables that need a test result (generated)

Written by `python -m prometheus.selection.thesisresults` from `docs/model_selection/assignments.json` with its detail files and `docs/arena_v2/results/large_results.json`. Do not edit by hand. The tables that need no test result are in `TABLES.md`; the plan of all figures and tables is `FIGURE_PLAN.md`.

## T3. Champion per problem, by version of the assignments

| Problem | v1 champion | v1 status | v2 champion | v2 status | v2 against the basic rule | Holm p | Decision |
|---|---|---|---|---|---|---|---|
| e_inflation | tft | experimental | tft | experimental | -9.8% vs mean_12 | 0.018 | better |
| e_market_return | lightgbm | basic_rule_only | lightgbm | basic_rule_only | +0.9% vs expanding_mean | 0.582 | inconclusive |
| e_recession | tft | basic_rule_only | tft | basic_rule_only | -4.9% vs base_rate | 0.539 | inconclusive |
| e_volatility | bigru | experimental | bigru | experimental | -32.5% vs mean_12 | 0.000 | better |
| n1_inflation | sarima | basic_rule_only | sarima | basic_rule_only | -33.9% vs seasonal_naive | 0.075 | inconclusive |
| n2_volatility | gru | provisional | lstm | provisional | -27.2% vs persistence | 0.000 | better |
| n3_return | ssm_selective | basic_rule_only | hybrid_tcn | basic_rule_only | +1.4% vs expanding_mean | 0.006 | worse |

A champion is named from validation losses alone; its status comes from the test comparison with the problem's basic rule after Holm's correction over the problems (protocol section 5). A negative difference means the champion is more accurate. Version 2 (PROTOCOL.md section 7): champions from the 300-draw validation losses; test comparisons from the Track L evaluation; the exploratory problems carry version 1's entries.

## T6. Track L hypotheses (figure F12)

|  | Problem | Comparison | Relative difference | 90% interval | Holm p | Decision | Written expectation |
|---|---|---|---|---|---|---|---|
| L1 | n1_inflation | dilated_cnn against sarima (D300 against C300) | +6.1% | -1.1% to +10.8% | 0.660 | inconclusive (neither shown) | the best deep model is not better (300 draws each) |
| L2 | n2_volatility | lstm against lightgbm (D300 against C300) | -1.4% | -4.1% to +1.6% | 0.877 | inconclusive (neither shown) | the best deep model is not better (300 draws each) |
| L3 | n3_return | nbeats against arima (D300 against C300) | -1.8% | -3.6% to -0.4% | 0.478 | inconclusive (neither shown) | the best deep model is not better (300 draws each) |
| L4 | n1_inflation | dilated_cnn against sarima (D300 against C3000) | +6.1% | -1.1% to +10.8% | 0.660 | inconclusive (neither shown) | not better (deep at 300, classical at 3,000 draws) |
| L5 | n2_volatility | lstm against lightgbm (D300 against C3000) | -1.5% | -4.3% to +1.7% | 0.877 | inconclusive (neither shown) | not better (deep at 300, classical at 3,000 draws) |
| L6 | n3_return | nbeats against catboost (D300 against C3000) | +0.6% | -0.1% to +1.3% | 0.660 | equivalent (within the 2% band) | not better (deep at 300, classical at 3,000 draws) |
| L7 | n1_inflation | hybrid_transformer against hybrid_transformer:classical (H300 against K300) | +1.1% | -0.2% to +2.2% | 0.660 | inconclusive (neither shown) | the circuit does not help (300 draws each) |
| L8 | n2_volatility | hybrid_transformer against hybrid_transformer:classical (H300 against K300) | +0.6% | +0.2% to +1.1% | 0.336 | equivalent (within the 2% band) | the circuit does not help (300 draws each) |
| L9 | n3_return | hybrid_tcn against hybrid_tcn:classical (H300 against K300) | -1.6% | -2.7% to -0.4% | 0.187 | inconclusive (neither shown) | the circuit does not help (300 draws each) |

Of the nine: 2 equivalent, 7 inconclusive. Block bootstrap of the monthly test losses, Holm's correction over the nine, a 2% band for equivalence; a negative difference means the first model is more accurate. Not significant is never read as equal.

## T7. Track L: what the longer search changed on the test period

| Problem | Family | Models | Moved beyond seed spread | of which better | of which worse | Median change in test loss |
|---|---|---|---|---|---|---|
| n1_inflation | Classical on 4 components | 3 | 2 | 0 | 2 | +0.0% |
| n1_inflation | Deep learning | 22 | 5 | 1 | 4 | +0.5% |
| n1_inflation | Hybrid | 6 | 3 | 1 | 2 | +0.3% |
| n1_inflation | Classical ML | 11 | 7 | 6 | 1 | -0.0% |
| n1_inflation | Quantum only | 2 | 0 | 0 | 0 | +0.2% |
| n2_volatility | Classical on 4 components | 3 | 2 | 2 | 0 | -0.2% |
| n2_volatility | Deep learning | 22 | 5 | 4 | 1 | -0.1% |
| n2_volatility | Hybrid | 6 | 2 | 2 | 0 | -1.4% |
| n2_volatility | Classical ML | 11 | 6 | 5 | 1 | -0.2% |
| n2_volatility | Quantum only | 2 | 0 | 0 | 0 | +0.3% |
| n3_return | Classical on 4 components | 3 | 1 | 1 | 0 | -0.0% |
| n3_return | Deep learning | 22 | 6 | 3 | 3 | +0.0% |
| n3_return | Hybrid | 6 | 1 | 0 | 1 | +0.7% |
| n3_return | Classical ML | 11 | 5 | 2 | 3 | +0.3% |
| n3_return | Quantum only | 2 | 1 | 0 | 1 | +2.7% |

Test loss of each model's selected setting after 300 search draws against the same model after 30 (track B). A change counts as moved only when it exceeds the spread over the five evaluation seeds. Descriptive: no test here decides anything.
