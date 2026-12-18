# Model arena v2: results and limitations

Research evidence only. Nothing here is a forecasting product or investment advice, and the repository's research-only
NO-GO status is unchanged.

Every number below is read from [results/](results/) (written by `python -m prometheus.arena.v2 report`) and can be
printed with `econosim arena2`. The protocol, [PROTOCOL.md](PROTOCOL.md), was written before any model of this study was
fitted. Champions were fixed from validation losses and committed
([manifests/champions.json](manifests/champions.json)) before any test prediction was made.

**Short answer.** With stronger classical baselines, networks that were checked and tuned, and three panels this
repository had not read, **no deep model was measurably better than the best classical model, and the quantum circuit
did not help.** The study was built to try to show the opposite. It did not. It also does not show that deep learning is
worse: in two of three panels the difference is inside the noise.

## 1. What was run

| Item | Count |
| --- | --- |
| Models | 6 basic rules, 12 econometric, 11 classical machine-learning, 3 classical models on 4 principal components, 22 deep networks, 6 hybrids (each with 4 controls), 2 quantum-only |
| Problems | 3 pre-specified panels (track N) and 4 exploratory US problems (track E) |
| Searches | 339, each 30 draws of at most 150 epochs (track B); the first 15 draws at 60 epochs are track A |
| Final refits and evaluations | 362 jobs; networks refitted with 5 seeds |
| Search compute | 170 hours of one thread (deep 117, hybrid 46, quantum 5, classical machine learning 2), see [COMPUTATIONAL_COST.md](COMPUTATIONAL_COST.md) |
| Failed jobs | 0 of 339 searches, 0 of 362 evaluations |

## 2. The six pre-specified comparisons

Negative: the first model is more accurate. Test windows, track B. Holm's correction over the six. "Equivalent" means
the 90% interval lies within ±2% of the reference's loss.

| | Panel | Comparison | Difference | 95% interval | Holm p | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| H1 | N1 inflation | best deep (`dilated_cnn`) against best classical (`sarima`) | +4.4% | -5.1% to +10.7% | 1.000 | inconclusive |
| H2 | N2 volatility | `gru` against `xgboost` | -1.3% | -4.4% to +2.1% | 1.000 | inconclusive |
| H3 | N3 excess return | `ssm_selective` against `arima` | -0.6% | -2.3% to +0.6% | 1.000 | inconclusive |
| H4 | N1 | hybrid `hybrid_tcn` against the same network with a classical layer for the circuit | +13.2% | +10.9% to +15.8% | 0.0003 | **worse** |
| H5 | N2 | `hybrid_lstm` against its control | -0.3% | -1.1% to +0.3% | 1.000 | equivalent |
| H6 | N3 | `hybrid_transformer` against its control | +0.3% | -0.8% to +1.2% | 1.000 | equivalent |

Source: [tables/hypotheses.md](tables/hypotheses.md); figure: ![hypotheses](figures/hypotheses.png)

**Reading.**

- Deep against classical (H1 to H3): no result is significant. The interval of H1 reaches +10.7% against the deep
  model; the intervals of H2 and H3 are narrower and centred near zero. The power column in the table says how large a
  difference each panel could have detected at 80% power: 11% (N1), 5% (N2), 2% (N3). Nothing smaller was detectable.
- The circuit (H4 to H6): in two panels it makes no difference worth more than 2%; in N1 it makes the hybrid TCN
  clearly **worse**. The one significant result of the study goes against the quantum part.
- Not significant is never read as equal. H1 to H3 stay inconclusive.

## 3. The panels, from best to worst on the test windows

This is descriptive. These rankings are made after the test windows were read, among dozens of models, and carry
selection bias: the model that tops a test ranking is partly the one that was lucky. The named champions of
section 2 are the only models whose roles were fixed in advance.

| Panel | Basic rule | Best classical (named on validation) | Best deep (named) | Best hybrid (named) |
| --- | --- | --- | --- | --- |
| N1 inflation | `seasonal_naive` | `sarima` 0.4849 | `dilated_cnn` 0.5063 | `hybrid_tcn` 0.6434 |
| N2 volatility | `persistence` | `xgboost` 0.4539 | `gru` 0.4479 | `hybrid_lstm` 0.4513 |
| N3 excess return | `expanding_mean` | `arima` 0.7709 | `ssm_selective` 0.7667 | `hybrid_transformer` 0.7647 |

Loss is the squared error divided by the series' training variance (1 means "no better than forecasting the training
mean"). The full leaderboards are in [tables/](tables/).

- **N1.** The best classical models (SARIMA 0.485; SVR, ETS and the MLP near 0.495) are within a few per cent of each
  other and of the best deep models. The deep model named on validation (`dilated_cnn`) was not the best deep model on
  the test windows (the plain `mlp`, 0.4948, was). Validation windows are few, and naming a champion from them is
  noisy.
- **N2.** The first five on the test windows are all deep (`tft` 0.4433 to `cnn_gru` 0.4456), but the margin over
  the best classical model is about 2% and is inside the noise (H2). Volatility is persistent and predictable, and a
  well-tuned GARCH, a gradient-boosted tree and a recurrent network all find the same structure.
- **N3.** No model beats the expanding mean in any meaningful way (the best is 0.1% better). The champions are 2.3% to
  3.1% worse than the mean. Monthly excess returns carry almost no forecastable signal here, so a more flexible model
  can only add variance. This is a pure-noise-like panel and it behaves like one.

## 4. The quantum part

### Is it implemented correctly? Yes, as far as these checks reach

[QUANTUM_VALIDATION.md](QUANTUM_VALIDATION.md): 216 cases against PennyLane agree to 1.3 × 10⁻¹⁵; backpropagated gradients
agree with the parameter-shift rule to 1.1 × 10⁻¹⁵; gradients flow through the circuit into the classical layers in
front of it. A hybrid that was broken (it saturated every angle) was found by a positive control and fixed before any
search.

### Does it help? No

| Evidence | Result |
| --- | --- |
| Pre-specified H4 to H6 | one **worse** (N1), two equivalent |
| Ablation over all six hybrid designs and the three panels: trained circuit against its classical-layer control (18 cases) | 10 equivalent, 5 inconclusive, 3 worse, none better |
| Same, against random frozen angles | the trained circuit is better in 4 of 18 cases (N1: `hybrid_mlp`, `hybrid_tcn`, `hybrid_transformer`; N2: `hybrid_tcn`) and worse in none |
| Circuit-only models against six classical comparison models (MLP, ridge and XGBoost, each on all inputs and on 4 principal components) | **Never better, in any of the seven problems.** VQC: worse than some comparison models in N1 (5 of 6, by 4% to 47%), N2 (4 of 6), N3 (3 of 6) and two exploratory problems, inconclusive otherwise. Quantum kernel: worse in N1 only (the three comparison models that read all inputs), equivalent or inconclusive elsewhere |

Source: [results/ablation_results.json](results/ablation_results.json) and
[results/quantum_results.json](results/quantum_results.json). Figure: ![ablations](figures/ablations.png)

**Reading.** A trained circuit is better than a random one in a few designs: the angles do learn something. It is never
better than a classical layer of the same size. In N1 the hybrid TCN is worse than its control by 13.2% and worse than
the same network with no circuit at all by 14.9% (both significant after correction), although it is better than the
frozen random circuit by 8.6%. The simulator is exact and limited to 4 to 8 qubits, so
no computational advantage could have shown. What is measured is *accuracy per parameter*, and the circuit adds
nothing there.

## 5. Secondary experiments (not part of the six; protocol section 6)

### Walk-forward: refit at the start of every test year

[results/walk_forward.json](results/walk_forward.json). The same four models, refitted at the start of each test year on
everything before it. Loss difference as a share of the reference's loss:

| | D against C | p | H against K | p |
| --- | --- | --- | --- | --- |
| N1 | +6.7% | 0.081 | +4.3% | 0.260 |
| N2 | -2.2% | 0.524 | +0.5% | 0.761 |
| N3 | -0.8% | 0.446 | -0.3% | 0.793 |

No walk-forward comparison reaches significance, and all signs for D against C agree with the main run. Two things
to read carefully: the significant circuit deficit of N1 (+13.2%) shrinks to +4.3% and is no longer significant under
refitting every year; and the signs of H5 and H6 flip, which is what noise around zero looks like. The N1 deficit is
therefore less robust than the single "worse" in section 2 suggests. Neither run is a better estimate than the
other; they answer slightly different questions (one fit against yearly refits).

### Size: does more data help the networks?

[results/size_experiment.json](results/size_experiment.json); figure: ![size](figures/size_experiment.png). Global models
of N1 trained on 1, 3, 6, 12 and 18 countries, all scored on the same 18 series.

| Countries | 1 | 3 | 6 | 12 | 18 |
| --- | --- | --- | --- | --- | --- |
| `dilated_cnn` | 0.598 | 0.561 | 0.542 | 0.523 | 0.500 |
| `svr` | 0.559 | 0.513 | 0.505 | 0.496 | 0.494 |
| `hybrid_tcn` | 0.752 | 0.746 | 0.668 | 0.621 | 0.699 |

The deep network improves with more countries (0.598 to 0.500) and closes most of its gap to the SVR (0.039 at one
country, 0.006 at eighteen; the gap is not monotone, it is larger at three). It does not overtake it at 18. This is
consistent with the usual intuition that networks need more data, but it does not show that they would win with more
of it: that would need more countries than exist in this source. The hybrid TCN is not monotone at all. One run per
size, no intervals; read it as a description.

## 6. Exploratory track (US problems; the test periods had been seen)

[tables/leaderboard_e_*.md](tables/). Nothing here is a test of anything.

- **Recession (175 test months, 14 of them recessions).** `patchtst` had the lowest test loss and the best F1
  (0.671), but `patchtst` was **not** the deep champion (`tft`, F1 0.08). XGBoost reaches F1 0.364 and ROC AUC 0.910;
  several models have a ROC AUC of 0.98 or more (`gru` 0.993, `stacked_lstm` 0.987, `svr` 0.985) and an F1 of exactly
  zero: they rank months well, but the threshold chosen on validation calls no month a recession. F1 here is
  dominated by that one threshold, chosen on a validation set that contains a single recession. Do not quote F1 from
  this problem without that sentence.
- **US inflation.** Classical models lead: `sarima` 0.709, `lasso` 0.726; the deep champion `tft` 0.818.
- **S&P 500 volatility.** EGARCH and GJR-GARCH lead (0.384); the named classical (`catboost`) and deep (`bigru`) models
  are close behind.
- **US market return.** Nothing beats the expanding mean by more than 0.3%.

## 7. Why did deep learning not win? What the evidence supports

The supervisor's expectation (networks usually beat classical models) was tested as a hypothesis, not assumed. The
evidence supports these readings, in order of how directly it was measured:

1. **It is not a bug that the checks could find.** Gradients of all 29 networks agree with finite differences to
   8 × 10⁻¹⁰; every network can memorise 16 random targets (DeepAR, trained by likelihood, to 0.06); on positive
   controls with a known signal the networks come within about 0.16 of the true function's loss, with two exceptions
   that follow from their design; pure noise is not "found" by any model (all score 1.00 to 1.03). Three real
   defects were found by those controls and fixed before any search
   ([IMPLEMENTATION_AUDIT.md](IMPLEMENTATION_AUDIT.md)). This does not prove there are no others.
2. **The first arena under-trained its networks.** One weight update per epoch, patience 30: part of the first arena's
   deep-learning shortfall on inflation was a training choice. This study trains with mini-batches and a 30-draw search.
3. **The panels carry little forecastable structure beyond what classical models find.** This is an interpretation:
   what was measured is that the best classical models are within a few per cent of the best networks in N1 and N2,
   and that nothing beats the expanding mean in N3. Volatility is persistent, monthly returns are close to
   unforecastable and inflation is seasonal, which is the usual explanation; it was not tested separately.
4. **Small data.** N1 has 18 series; the size experiment shows the network gaining from more data without overtaking.
5. **Selection from short validation windows is noisy.** In all three pre-specified panels the deep model named on
   validation was not the best deep model on the test windows (N1 `mlp`, N2 `tft`, N3 `dilated_cnn`).
6. **The search budget is bounded.** 30 draws a model is small for a 12-dimensional deep search. **Track L**
   (protocol section 9) repeats the search at 300 draws for every searched model, and at 3,000 for the classical
   machine-learning models, to see whether the budget is the explanation. It was **running when this document was
   written; its results are not in this document.**

## 8. Limits (read before quoting anything)

- **Research evidence, not a product.** Out-of-sample accuracy on historical data says nothing about a trading
  strategy, and the repository's NO-GO decision is unchanged.
- **Reduced implementations.** The named architectures (PatchTST, TFT, N-HiTS, S4D, Mamba-like, DeepAR and so on) are
  small versions written for this study. None reproduces a published model or its training recipe. A negative result
  here is not a verdict on the published model.
- **Track N is new to the repository, not to the world.** The authors know roughly what happened in these years. The
  panels are the latest data revisions (not real-time vintages). The history is the timestamp; this is not an external
  registration.
- **Primary results were read before Track L was defined.** Track L's protocol amendment says so. Track L is a
  robustness track with its own Holm family and does not replace H1 to H6.
- **Statistical power.** N1's test windows could only detect differences of about 11%; a difference of 4% is not
  evidence of "no difference".
- **Search noise.** Seed-to-seed standard deviations of the test loss are in the result files (`seed_loss_sd`); a
  difference below about twice that is not a ranking.
- **Equal budgets are not equal effort.** Classical machine-learning models have lower-dimensional search spaces than
  networks, so 30 draws cover them better. Track L compares at equal draws (300 each, comparisons L1 to L3) and
  also, on purpose unequally, with 3,000 draws for the classical machine-learning models against 300 for the
  networks (L4 to L6), to show how much of any gap is budget.
- **Exact simulation only.** No shots, no hardware noise, no quantum hardware, at most 8 qubits.
- **Cost figures are comparable only roughly.** One thread a job with other jobs running; FLOPs and energy were not
  measured ([COMPUTATIONAL_COST.md](COMPUTATIONAL_COST.md)).
- **The confirmatory protocol is untouched.** This study reads none of its data.

## 9. Where everything is

| Question | File |
| --- | --- |
| What was promised, and when | [PROTOCOL.md](PROTOCOL.md) |
| How it was built | [METHODOLOGY.md](METHODOLOGY.md) |
| Every architecture, read off the code | [MODEL_ARCHITECTURES.md](MODEL_ARCHITECTURES.md) |
| Data | [DATASET_INVENTORY.md](DATASET_INVENTORY.md) |
| Were the v1 and v2 implementations right | [IMPLEMENTATION_AUDIT.md](IMPLEMENTATION_AUDIT.md) |
| Is the quantum part right | [QUANTUM_VALIDATION.md](QUANTUM_VALIDATION.md) |
| How settings were chosen | [HYPERPARAMETER_SEARCH.md](HYPERPARAMETER_SEARCH.md) |
| Tests and corrections | [STATISTICAL_ANALYSIS.md](STATISTICAL_ANALYSIS.md) |
| What it cost | [COMPUTATIONAL_COST.md](COMPUTATIONAL_COST.md) |
| The answer to each supervisor question | [SUPERVISOR_FEEDBACK_RESPONSE.md](SUPERVISOR_FEEDBACK_RESPONSE.md) |
| Run it | `econosim arena2`; web: Model Arena page; reproduce: `python -m prometheus.arena.v2 {search,champions,evaluate,report}` |
