# Model arena v2: protocol

**Question.** Under stronger classical baselines, properly trained networks and data that this repository has not
read, does model complexity buy forecasting accuracy? The study is built to try to show that it does.

**Why it exists.** A supervisor asked which classical and deep-learning models were applied, what the networks look
like, how the quantum part is combined with them, whether the datasets are comparable, what the basic forecasting
rule is, and whether the deep-learning and hybrid implementations are right. [The first arena](../MODEL_ARENA_PROTOCOL.md)
and its recorded result stay exactly as they are.

**Status.** Written on 16 December 2026, after the first arena's results had been seen, and before any v2 model was
fitted and before any value of a new panel below was read. (Three of the new files were requested once to see that
their servers answer; they were deleted unread.) It is not the frozen
[confirmatory protocol](../CONFIRMATORY_PROTOCOL.md) and reads none of its data. The repository's history is the
timestamp; it is not an external registration.

## 1. Two kinds of evidence

| Track | Data | What its results are |
| --- | --- | --- |
| **E** | the four US problems of the first arena | **exploratory**: their test periods have been seen |
| **N** | three new panels (below) | **pre-specified**: tests of the hypotheses in section 6 |

Track N is new to this repository, not to the world. Its authors know roughly what happened in these years, the US
industry portfolios move with the S&P 500 that the repository has studied, and every series is the latest revision.

## 2. The new panels (track N)

All monthly, all cut at target month 2026-09. A sample is one series at one month.

| Panel | Series | Source | Predict (next month) | Train / validation / test (by target month) |
| --- | --- | --- | --- | --- |
| **N1 inflation** | CPI of AT BE CA CH CL DE DK ES FI FR GB IT JP KR MX NL NO SE | BIS long consumer prices, monthly index | annualised log change, 1200·Δlog CPI | to 2004-12 / 2005-2011 / 2012- |
| **N2 volatility** | market of Japan, Europe, Asia Pacific ex Japan; 12 US industry portfolios | Kenneth R. French Data Library, daily | log realised volatility, ½·log Σr² | to 2002-12 / 2003-2010 / 2011- |
| **N3 excess return** | the same 15 series | the same, daily compounded to months | monthly return over the risk-free rate, percent | to 2002-12 / 2003-2010 / 2011- |

- N1 starts 1970-01. A country is dropped, and listed, if its series has a gap, starts after 1975-01 or ends before
  2026-06. No US series (the confirmatory protocol reserves future US CPI).
- A month of N2/N3 needs at least 15 trading days.

**Information set, the same for every model.** The series' own history up to the decision month t, and the calendar
month of t+1. For N2 and N3 that history includes what is derived from daily returns: log volatility of the month,
of the last five days, the absolute last daily return, and the monthly return; a learned model sees them as the
channels of its window (at most 36 months). Econometric recursions use the series' whole past; GARCH models use the
daily returns directly. No model sees another series' future or present: a **global** (pooled) model learns its
weights from all series of a panel but forecasts each from that series' own history. Scaling uses each series'
training part only.

## 3. Models

| Family | Models | Fitted |
| --- | --- | --- |
| Basic rules | persistence, expanding mean, mean of the last 12 months, seasonal naive (N1) | per series |
| Econometric | exponential smoothing, AR(p), ARIMA, SARIMA (N1), GARCH, EGARCH, GJR-GARCH and HAR-RV (N2) | per series |
| Classical ML | ridge, lasso, elastic net, random forest, extra trees, gradient boosting, XGBoost, LightGBM, CatBoost, SVR, RBF kernel ridge | global |
| Deep learning | MLP, deep MLP, residual MLP, RNN, LSTM, stacked LSTM, GRU, stacked GRU, bidirectional GRU, 1-D CNN, dilated causal CNN, TCN, CNN-LSTM, CNN-GRU, N-BEATS, N-HiTS, DeepAR, PatchTST, temporal fusion transformer, transformer encoder, S4D, selective state space | global |
| Quantum only | variational circuit, quantum kernel ridge | global, on four principal components |
| Hybrid | MLP, GRU, LSTM, CNN, TCN and transformer encoder, each feeding a variational circuit | global |

The deep architectures are reduced implementations named for what they borrow; none is claimed to reproduce a
published model. SVR and the two kernel methods learn from a seeded subsample of at most 4,000 training samples,
because their cost grows with the square of the sample.

On track E, ARIMAX, VAR, logistic and probit regression are added where a problem has other inputs or is a
classification.

**Quantum ablations**, for each hybrid, same encoder and same training: (a) trainable circuit; (b) the circuit
frozen at its random initial weights; (c) a classical layer of about as many parameters in its place; (d) the
bottleneck kept, nothing in the circuit's place; (e) no bottleneck: the encoder feeds the head directly. The
circuit-only models are also compared with ridge, XGBoost and a small network on the same four components and on all
inputs.

## 4. Tuning and training

- Search: Optuna's TPE sampler, seed 100, on validation loss only. Width 16-256, depth 1-4, learning rate
  1e-5 to 1e-2, dropout 0-0.5, weight decay 1e-7 to 1e-2, batch 32-256, lookback 6, 12, 24 or 36, Adam or AdamW.
  Qubits 2, 4, 6, 8; circuit depth 1, 2, 4; data re-uploading or one angle embedding; linear, ring or full
  entanglement.
- **Track A, equal budget:** the same number of trials and the same epoch limit for every tunable model.
- **Track B, expanded:** more trials and epochs per model. **The primary comparisons use track B.**
- Mini-batch training, gradient clipping at norm 1, early stopping on validation loss.
- The numbers of trials and epochs are fixed after a timing pilot that reads training and validation samples only,
  and are written in the amendment table below **before any test prediction is computed**. The code enforces the
  order: test samples are predicted only from a written selection file.
- The chosen setting is trained with seeds 0-4. A model's loss is the mean over seeds; the average forecast of the
  five is reported separately.

## 5. Measures

- **Primary loss (track N):** squared error divided by the series' training variance, averaged over the series of a
  panel in each target month. One number a month; series that move together are not counted as independent.
- **Also:** MSE, RMSE, MAE, MASE, bias, out-of-sample R² and skill against the basic rule, directional accuracy
  (N3), QLIKE (N2), 90% interval coverage and CRPS from a normal law with the validation residuals' spread (DeepAR
  from its own).
- **Recession (track E):** the Brier score stays primary. Also accuracy, balanced accuracy, precision, recall, F1,
  macro F1, Matthews correlation, ROC-AUC, PR-AUC, log loss, calibration and the confusion matrix. The threshold
  maximises F1 on validation and is fixed before test; 0.5 is shown beside it.

## 6. Hypotheses and decision rule

In each panel: **C** is the classical model (basic rule, econometric or classical ML) with the lowest validation
loss; **D** the deep model with the lowest validation loss; **H** the hybrid with the lowest validation loss and
**K** its control (c). Test losses never choose anything.

| | Comparison | Written expectation |
| --- | --- | --- |
| H1 | N1: D against C | D is not better than C |
| H2 | N2: D against C | D is not better than C |
| H3 | N3: D against C | D is not better than C |
| H4 | N1: H against K | the circuit does not help |
| H5 | N2: H against K | the circuit does not help |
| H6 | N3: H against K | the circuit does not help |

- Paired moving-block bootstrap of the monthly loss difference, blocks of 12 months, 20,000 resamples, seed 0;
  Holm's correction over the six, family-wise 5%.
- **Better / worse:** the corrected test rejects, by sign. **Equivalent:** the 90% interval of the difference lies
  within ±2% of C's (or K's) loss. **Inconclusive:** neither. Not significant is never read as equal.
- Secondary, not part of the family: every model against C (Holm within the panel), the Model Confidence Set, blocks
  of 6 and 24, Diebold-Mariano with the Harvey-Leybourne-Newbold correction, per-series results, a yearly
  expanding-window refit of C, D, H and K with the chosen settings, and **the size experiment**: global models of N1
  trained on 1, 3, 6, 12 and all countries, scored on the same test months of the same first country set.

## 7. Verification before any result counts

Gradient checks against finite differences; the parameter-shift rule for the circuit; the circuit against
PennyLane; each network able to memorise a small batch; positive controls with a known signal and pure-noise
problems; leakage tests (changing the future must not change a feature or a training statistic).

## 8. Amendments and deviations

| When | What | Why | Test predictions seen at the time? |
| --- | --- | --- | --- |
| 2026-12-16, after the protocol's commit (`151938f`) | new panels downloaded; all 18 countries passed the eligibility rule | planned step | no |
| 2026-12-16, after the timing pilot | **Budget.** Track B: 30 draws a model, 150 epochs; track A: the first 15 of them (random draws, so independent of any result) under 60 epochs, read off the same runs. Patience 15 for both | the pilot (training and validation samples only) | no |
| 2026-12-16, after the timing pilot | Width 256 is searched only for the dense networks (MLP, deep and residual MLP, N-BEATS, N-HiTS); the others stop at 128 | one trial of a 256-wide convolutional or recurrent network took minutes on a CPU thread | no |
| 2026-12-16, during verification (section 7) | A final normalisation added to the transformer stacks; the hybrid's projection reads a normalised encoding | on a seasonal control the hybrid transformer's encoding grew until every angle sat at the end of the `tanh`, and no gradient returned | no |
| 2026-12-16, during verification | Dilated CNN and TCN are deepened until their receptive field spans the window | with depth 2 the dilated CNN could not see month 12 of a 12-month window, which breaks the common information set | no |
| 2026-12-16, during verification | State-space layers start with step 0.1 | the borrowed block forgot a year-old value almost entirely before training and failed the seasonal control | no |
| 2026-12-16, before the search | Econometric orders are chosen for each series on its validation loss. Orders tried: exponential smoothing (level; damped trend; N1 also seasonal), AR(1-24), ARIMA up to (3,1,2), SARIMA (p≤2, d≤1, P≤1, D≤1, one moving-average term each). GARCH models use a constant mean, Student-t errors and 21 days, plus a constant fitted on training to undo the log-of-expectation bias | details section 3 leaves open | no |
| 2026-12-16, before the search | Gradient boosting is scikit-learn's histogram version. Hybrid circuits' angles are not weight-decayed. Forecast intervals and CRPS use each series' validation residual spread | details left open | no |
| 2026-12-16, before the search | Size experiment: the sets are runs of neighbouring countries, started once at every country and scored on that country, three seeds. Walk-forward: at each test year refit on everything before it; models that stop early hold out the last 24 months; three seeds | section 6 did not say how | no |
| 2026-12-17, after the last of the 362 evaluation jobs finished and before any evaluation result was opened | **Track L, large search budget**, section 9. Reported separately; it does not replace track B, whose results stay the primary ones | the owner asked for many more search iterations, answering the doubt whether the deep models were tuned enough | no: the evaluation outputs of all 362 jobs exist on disk and have not been read |
| 2026-12-17, evening, after the primary track B results (H1-H6 and the leaderboards) had been read | **Track L scope changed** from the leading models only to every searched model of the three track N panels, 300 draws each, run in the priority order of section 9; the cheap models then continue to 3,000. Section 9 is rewritten | the owner chose the larger scope after comparing the costs. The scope rule names no model from a test result: it is "every model", ranked by track B validation loss and by measured search seconds | **yes**: the track B results were read; no track L search had started and no track L result exists |
| 2026-12-25, while the last track L search (N1, TCN, 300 draws) still ran | **Track L evaluation code** (`arena/v2/large_eval.py`, section 9's mechanics). (1) Champions: C300, D300, H300 and K300 from the 300-draw points of the selection files' curves, C3000 from the 3,000-draw points; the basic rules and econometric models enter both with their track B validation losses (they take no draws). The file records the SHA-256 of every selection file read and is written once. (2) `evaluate` refuses to run unless `champions_large.json` is tracked by git with no change against HEAD and every selection file still has its recorded digest. (3) Each curve point is evaluated through `study.evaluate` unchanged (seeds 0-4 for stochastic models); a point whose setting equals an earlier point's is not refitted, and the 30-draw point is track B's own evaluation where `prefix_matches_track_b` holds. K is evaluated at 300 draws only. (4) The change from track B is the test loss at 30 against 300 draws, compared with the larger of the two seed spreads. (5) Estimated cost from the recorded trial seconds: about 45 processor-hours, at least 5.4 hours on any number of workers (the longest job is N1's TFT, five seeds) | section 9 named the evaluation, not these mechanics | no: no track L test prediction exists; only validation losses and trial seconds were read |

## 9. Track L: a much larger search budget (added 2026-12-17, revised the same evening)

**History.** The first version of this section (commit `ec93b55`) was written before any evaluation result was
read and named a smaller scope. The owner then chose the larger scope below. This revision was written after the
track B results had been read, as the amendment table says; it uses validation losses and measured search
seconds only.

**Purpose.** Track B gave every model 30 draws. Track L asks whether the primary reading changes when the search
is ten times larger, and for the cheap models a hundred times. It is a robustness track. The primary comparisons
H1-H6 stay on track B and are not replaced, re-ranked or re-tested by anything below.

**Scope.** The three panels of track N. Track E is left out: its validation sets hold 78, 119, 239 and 239
windows, too few to tell thousands of draws apart from noise. In each panel, **every model that track B searched**:
14 cheap ones (eleven classical machine-learning models and the three that read four principal components), 22
deep, 6 hybrid and 2 quantum-only models, 44 in all. The basic rules and the econometric models take no draws
(their candidates are a fixed grid), so their track L result is their track B result. The hybrid's control K
takes H's setting, as in track B, and needs no search of its own.

**Budget.** 300 draws for every searched model, 150 epochs, patience 15, the sampler and seed of track B (TPE,
seed 100, 15 start-up draws). TPE is sequential and the seed is fixed, so the first 30 draws of a longer search
are the 30 draws of track B: the track B journal is copied in and its trials are replayed, not fitted again,
and each selection file records whether the replay found the same best setting
(`prefix_matches_track_b`). For the same reason the first *n* draws of a longer run are an *n*-draw run. The
eleven classical machine-learning models then continue to 3,000 draws, in files of their own.

**Order.** The plan, `manifests/large_plan.json`, is written from the track B validation losses and the measured
track B search seconds before the first track L draw. Within a stage the longest search starts first.

| Stage | Jobs | What |
| --- | --- | --- |
| 0 | 42 | the cheap models, 300 draws |
| 1 | 15 | in each panel, the deep model D and the three that follow it on track B validation loss, and the hybrid H: 300 draws |
| 2 | 75 | every other deep, hybrid and quantum-only model, 300 draws |
| 3 | 33 | the eleven classical machine-learning models, 300 to 3,000 draws |

A stopped run goes on from its journals. If it is stopped before a stage is complete, the report says which stages
exist. A comparison whose models are missing is reported as not run, and Holm's correction is taken over those
that ran; the family below is otherwise fixed.

**Before any track L test prediction**, the models that stand for C, D, H and K are named by the rule of section 6
from the track L validation losses (300 draws) and written to `manifests/champions_large.json`; C at 3,000 draws is
named the same way among the basic rules, the econometric models and the classical models at 3,000 draws. The
code refuses to predict a test month from any other file.

**Evaluation.** The selected setting of each model is trained with seeds 0-4 and scored once on the test months,
as in track B. A hybrid is scored with the trainable circuit and with the classical-layer control; the other
ablations of section 3 stay a track B matter. Each model is also scored at the settings it would have chosen after
30, 100, 300, 1,000 and 3,000 draws (cheap models) or 30 and 300 draws (the others), from the same run.

**Hypotheses, a family of their own** (Holm over the nine, family-wise 5%, same bootstrap and decision rule as
section 6):

| | Comparison | Written expectation |
| --- | --- | --- |
| L1-L3 | each panel: best deep model against best classical model, **300 draws each** (equal trials) | not better |
| L4-L6 | each panel: best deep model at 300 draws against best classical model at 3,000 draws (equal order of compute) | not better |
| L7-L9 | each panel: H against K, 300 draws each | the circuit does not help |

"Best" is the lowest validation loss at that budget.

**What is reported besides the tests.**

- A tuning curve for every model: validation loss and test loss of the setting chosen at each number of draws. If
  the validation loss keeps falling while the test loss does not, the extra draws fitted the validation set, and
  the report says so.
- The change in test loss from track B to track L for each model, and whether it exceeds the spread across the
  five seeds.
- The cost: measured seconds per model. Before the run it was expected to take about 1,500 hours of one
  processor, five to six days on fourteen (an estimate from the track B times, not a measurement).

**Limits stated in advance.**

- Ten times more draws for the deep models is still a small search. A negative result for deep models here does
  not show that no setting works.
- Track L is not independent of track B: the same panels, the same test months. It adds a robustness reading, not
  a second confirmation. Only data published after the date of `champions.json` can confirm.
- The scope was widened after the track B results were read. It is "every model", so no result could have chosen
  it, but the reader should know the order of events.
- Results are reported in whichever direction they fall.
