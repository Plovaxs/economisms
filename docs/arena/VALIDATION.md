# Model arena: validation report

**Status.** Every check below was added **after** the first result had been seen. It verifies and stress-tests that result; it does not replace the pre-registered rule ([protocol](../MODEL_ARENA_PROTOCOL.md)), and it is not an independent human review.

## 1. Verdict

**In the recorded, pre-registered run no deep-learning, quantum or hybrid model was better than the best classical model. Over 8 analyses, 1 of 224 model-by-analysis cells (7 advanced models, 4 problems) came out better:**

- **Neural network (MLP) on Inflation, next month, yearly refit**: -15.8% error against Kernel ridge (RBF). Read it with care: Kernel ridge (RBF) itself fell from +14.9% to +1.7% skill when refitted every year. Against Linear / logistic regression (+16.1% skill), the strongest classical model of that analysis, the difference is -1.3% and the verdict is **no detectable difference**. With 24-month blocks against Kernel ridge (RBF): no detectable difference; Diebold-Mariano p = 0.044, 0.39 after Holm's adjustment.

Best model of each family (picked on validation data, before the test period was scored), with its skill against the naive rule on the test months and its recorded verdict against the classical one (**B** better, W worse, · no detectable difference):

| Problem | Classical | Deep | Quantum | Hybrid |
|---|---|---|---|---|
| Recession, 6 months ahead | Kernel ridge (RBF) +1.4% | Neural network (MLP) -39.4% · | Variational quantum circuit +0.4% · | Hybrid GRU + quantum -13.3% · |
| Inflation, next month | Kernel ridge (RBF) +14.9% | Neural network (MLP) +10.9% · | Variational quantum circuit +0.3% W | Hybrid MLP + quantum +11.7% · |
| S&P 500 volatility, next month | Linear / logistic regression +20.3% | Recurrent network (GRU) +23.0% · | Quantum kernel ridge -0.5% W | Hybrid GRU + quantum +21.1% · |
| Market excess return, next month | Naive rule +0.0% | Convolutional network -1.3% W | Variational quantum circuit -6.3% W | Hybrid GRU + quantum -0.2% · |

The same 12 comparisons under every analysis:

| Analysis | Better | Worse | No detectable difference |
|---|---|---|---|
| recorded run | 0 | 4 | 8 |
| block 3 | 0 | 4 | 8 |
| block 6 | 0 | 2 | 10 |
| block 12 | 0 | 2 | 10 |
| block 24 | 0 | 1 | 11 |
| Diebold-Mariano | 0 | 0 | 12 |
| 10 seeds | 0 | 2 | 10 |
| yearly refit | 1 | 3 | 8 |

The 10-seed run picks its own family bests on validation data; its own answer reads: "Of 12 comparisons of a deep, quantum or hybrid model with the best classical model, 0 were better, 2 worse and 10 showed no detectable difference."

Over all deep, quantum and hybrid models:

- **Worse under every analysis:** Variational quantum circuit (S&P 500 volatility, next month).
- **Recorded as worse, but not under every analysis:** Variational quantum circuit (Inflation, next month); Quantum kernel ridge (S&P 500 volatility, next month); Convolutional network (Market excess return, next month); Variational quantum circuit (Market excess return, next month).
- **Not recorded as worse, but worse under at least one analysis:** Neural network (MLP) (Recession, 6 months ahead) under yearly refit; Recurrent network (GRU) (Recession, 6 months ahead) under yearly refit; Quantum kernel ridge (Recession, 6 months ahead) under yearly refit; Hybrid MLP + quantum (Recession, 6 months ahead) under yearly refit; Hybrid GRU + quantum (Recession, 6 months ahead) under block 3, yearly refit; Recurrent network (GRU) (Inflation, next month) under 10 seeds; Hybrid GRU + quantum (Inflation, next month) under 10 seeds; Neural network (MLP) (Market excess return, next month) under block 24, 10 seeds, yearly refit.

| Check | Result |
|---|---|
| Data match the publishers | 7 pass, 1 note, 0 fail (section 2) |
| Targets and naive forecasts rebuilt from raw files | largest gap 5.9e-14 |
| Recorded losses recomputed from saved predictions | largest relative gap 8.4e-14 |
| Models rebuilt outside the arena's code | 52 model-problem pairs, largest prediction gap 2.9e-05 |
| Leakage tests | 12 of 12 pass |
| Placebo (pure noise) | 0 false "better" in 180 comparisons |

## 2. The data are what their publishers say

| Check | Status | Detail |
|---|---|---|
| data files match their SHA-256 manifest | pass | 29 files, 0 differ |
| market factor against Ken French's file as published today | note | 1203 months; Mkt-RF identical in 93.27%; the publisher has revised the rest (largest 1.00 points) since the snapshot was verified identical on 2026-11-25 |
| market-return verdicts on today's revised factors | pass | 0 of 14 verdicts change |
| CPI index agrees with the BLS API (series CUSR0000SA0) | pass | 351 months 1994-2023; largest gap 0.097% (seasonal factors are re-estimated every year); median gap 0.000%; monthly inflation correlation 0.9974 |
| year-on-year inflation agrees with the separate unadjusted BLS file | pass | 195 months; median gap 0.040 points, largest 0.266 |
| recession dates equal NBER's published table | pass | 16 recessions on nber.org since 1926, 16 in the code |
| S&P 500 closes move with the independent French market factor | pass | 1144 months, correlation 0.9893 |
| the worst day in the index is Black Monday | pass | 1987-10-19 -20.47% (published: 1987-10-19, -20.47%) |

## 3. The numbers reproduce, and the models are what they claim to be

Targets and naive forecasts were rebuilt from the raw files with separate code; every model was refitted, its test predictions saved (`validation/predictions.csv.gz`), and each reproduced a second way: regressions and RBF kernels by scikit-learn, every neural network by a NumPy forward pass, every quantum circuit and the quantum kernel by PennyLane.

| Model | Rebuilt with | Largest prediction gap over the four problems |
|---|---|---|
| Linear / logistic regression | scikit-learn | 2.9e-05 |
| Kernel ridge (RBF) | scikit-learn | 9.8e-15 |
| Control of the quantum kernel: RBF kernel | scikit-learn | 1.3e-13 |
| Quantum kernel ridge | PennyLane + scikit-learn | 1.5e-05 |
| Neural network (MLP) | NumPy | 7.5e-07 |
| Recurrent network (GRU) | NumPy | 6.3e-07 |
| Convolutional network | NumPy | 1.1e-06 |
| Variational quantum circuit | NumPy + PennyLane | 2.4e-06 |
| Hybrid MLP + quantum | NumPy + PennyLane | 2.9e-06 |
| Hybrid GRU + quantum | NumPy + PennyLane | 2.4e-06 |
| Control of the circuit: small network | NumPy | 6.1e-07 |
| Control of the MLP hybrid | NumPy | 3.4e-07 |
| Control of the GRU hybrid | NumPy | 3.9e-07 |

Leakage tests, run on each of the four problems:

- test targets replaced: every prediction identical: 4 of 4 pass
- future inputs replaced: validation predictions and choices identical: 4 of 4 pass
- no training or validation target reaches into the next period: 4 of 4 pass

## 4. Could the test have seen a real advantage?

A rule that never says "better" proves nothing unless it can. Three synthetic problems with a real advantage built in were run through the same code and rule:

- **sparse signal, market-sized sample (630 training months)** (reference: Kernel ridge (RBF)). Better: Recurrent network (GRU), Hybrid GRU + quantum.
- **sparse signal, large sample (2400 training months)** (reference: Kernel ridge (RBF)). Better: Recurrent network (GRU), Convolutional network, Hybrid GRU + quantum.
- **quantum teacher, market-sized sample (630 training months)** (reference: Kernel ridge (RBF)). Better: Variational quantum circuit, Quantum kernel ridge.

Skill against the naive rule, and the verdict, on each synthetic problem:

| Model | sparse signal, market-sized sample (630 training months) | sparse signal, large sample (2400 training months) | quantum teacher, market-sized sample (630 training months) |
|---|---|---|---|
| Naive rule | +0.0% · | +0.0% · | +0.0% W |
| Linear / logistic regression | -0.2% · | +0.0% · | +20.8% W |
| Kernel ridge (RBF) | -1.1% ref | -0.1% ref | +32.0% ref |
| Neural network (MLP) | -3.5% W | -0.9% · | +31.8% · |
| Recurrent network (GRU) | +10.0% **B** | +69.4% **B** | +10.6% W |
| Convolutional network | -0.8% · | +79.8% **B** | +8.9% W |
| Variational quantum circuit | -1.1% · | -1.3% · | +82.8% **B** |
| Quantum kernel ridge | +0.3% · | -1.4% · | +87.3% **B** |
| Hybrid MLP + quantum | -1.0% · | -0.3% · | +31.5% · |
| Hybrid GRU + quantum | +54.1% **B** | +77.7% **B** | +10.8% W |

**Placebo.** 20 problems of pure noise: 0 false "better" in 180 comparisons (0 of 20 problems had any; the rule allows about 1 in 20).

**What size of improvement the real test periods could detect** (80% power), as a share of the classical reference's loss:

| Model | Recession, 6 months ahead | Inflation, next month | S&P 500 volatility, next month | Market excess return, next month |
|---|---|---|---|---|
| Naive rule | 5.1% | 24.8% | 35.3% | reference |
| Linear / logistic regression | 259.5% | 8.0% | reference | 1.7% |
| Kernel ridge (RBF) | reference | reference | 8.9% | 1.8% |
| Neural network (MLP) | 198.6% | 9.2% | 13.0% | 5.3% |
| Recurrent network (GRU) | 41.6% | 7.7% | 8.3% | 5.4% |
| Convolutional network | 12.3% | 7.7% | 10.1% | 1.7% |
| Variational quantum circuit | 36.4% | 36.9% | 65.7% | 8.7% |
| Quantum kernel ridge | 4.0% | 27.5% | 35.4% | 2.7% |
| Hybrid MLP + quantum | 34.0% | 8.0% | 29.4% | 3.3% |
| Hybrid GRU + quantum | 23.1% | 8.8% | 10.6% | 1.5% |

## 5. Every model, every measure

Skill is the percentage by which a model's squared error (Brier score for the recession) is below the naive rule's, with a 95% block-bootstrap interval. "vs classical" is the loss difference from the classical reference as a percentage of its loss (negative is more accurate), with the family-wise interval of the protocol at 100,000 resamples. DM p / Holm is the Diebold-Mariano p-value before and after Holm's adjustment. MCS p is the Model Confidence Set p-value (20,000 resamples): below 0.10 the model is outside the 90% set of possible best models.

### Recession, 6 months ahead

175 test months, 2008-07 to 2023-01. Classical reference: Kernel ridge (RBF). Only 14 of the 175 months are recession months, so ratios such as skill have very wide, unstable intervals here.

| Model | Loss | Root loss | MAE | Skill vs naive [95%] | vs classical [family-wise] | DM p / Holm | MCS p | Log loss | ROC AUC |
|---|---|---|---|---|---|---|---|---|---|
| Naive rule | 0.075099 | 0.274 | 0.1147 | +0.00% [+0.0, +0.0] | +1.4% [-4.4, +3.2] | 0.4422 / 1.0000 | 0.910 | 0.2938 | 0.500 |
| Linear / logistic regression | 0.143 | 0.3781 | 0.1646 | -90.41% [-6152.4, +3.0] | +93.2% [-6.1, +350.9] | 0.1855 / 1.0000 | 0.383 | 1.0972 | 0.838 |
| Kernel ridge (RBF) | 0.074031 | 0.2721 | 0.08108 | +1.42% [-3.9, +93.6] | reference |  | 0.910 | 0.3791 | 0.875 |
| Neural network (MLP) | 0.10471 | 0.3236 | 0.1387 | -39.43% [-3965.1, +34.0] | +41.4% [-78.1, +231.5] | 0.4614 / 1.0000 | 0.781 | 0.3868 | 0.874 |
| Recurrent network (GRU) | 0.084996 | 0.2915 | 0.1018 | -13.18% [-876.1, +8.1] | +14.8% [-2.8, +54.2] | 0.1958 / 1.0000 | 0.760 | 0.3468 | 0.870 |
| Convolutional network | 0.07819 | 0.2796 | 0.08101 | -4.12% [-5.9, +99.5] | +5.6% [-0.9, +16.0] | 0.2449 / 1.0000 | 0.781 | 0.4294 | 0.908 |
| Variational quantum circuit | 0.074801 | 0.2735 | 0.1692 | +0.40% [-755.9, +9.2] | +1.0% [-31.2, +21.9] | 0.9281 / 1.0000 | 0.910 | 0.2773 | 0.583 |
| Quantum kernel ridge | 0.075791 | 0.2753 | 0.0868 | -0.92% [-2.8, +86.5] | +2.4% [-1.3, +5.1] | 0.3376 / 1.0000 | 0.888 | 0.2990 | 0.819 |
| Hybrid MLP + quantum | 0.070625 | 0.2658 | 0.1069 | +5.96% [-239.9, +15.9] | -4.6% [-34.6, +18.5] | 0.6542 / 1.0000 | 1.000 | 0.2709 | 0.832 |
| Hybrid GRU + quantum | 0.085082 | 0.2917 | 0.1004 | -13.29% [-425.0, +1.7] | +14.9% [-0.4, +31.7] | 0.0377 / 0.3389 | 0.781 | 0.4009 | 0.611 |

### Inflation, next month

218 test months, 2005-02 to 2023-03. Classical reference: Kernel ridge (RBF).

| Model | Loss | Root loss | MAE | Skill vs naive [95%] | vs classical [family-wise] | DM p / Holm | MCS p |
|---|---|---|---|---|---|---|---|
| Naive rule | 15.868 | 3.983 | 2.772 | +0.00% [+0.0, +0.0] | +17.5% [+3.1, +40.0] | 0.0101 / 0.0911 | 0.322 |
| Linear / logistic regression | 14.14 | 3.76 | 2.535 | +10.89% [+2.3, +16.3] | +4.7% [+0.1, +12.3] | 0.0390 / 0.3122 | 0.923 |
| Kernel ridge (RBF) | 13.502 | 3.675 | 2.455 | +14.91% [+7.5, +23.9] | reference |  | 1.000 |
| Neural network (MLP) | 14.132 | 3.759 | 2.516 | +10.94% [+2.0, +18.1] | +4.7% [-0.8, +13.3] | 0.0711 / 0.4265 | 0.955 |
| Recurrent network (GRU) | 14.152 | 3.762 | 2.517 | +10.81% [-0.7, +19.2] | +4.8% [-0.1, +11.8] | 0.0396 / 0.3122 | 0.905 |
| Convolutional network | 13.802 | 3.715 | 2.491 | +13.02% [+4.1, +19.8] | +2.2% [-3.1, +9.8] | 0.3152 / 0.6304 | 0.955 |
| Variational quantum circuit | 15.816 | 3.977 | 2.666 | +0.33% [-32.0, +14.4] | +17.1% [-0.1, +54.0] | 0.0937 / 0.4586 | 0.525 |
| Quantum kernel ridge | 14.206 | 3.769 | 2.596 | +10.48% [-7.0, +23.3] | +5.2% [-21.1, +22.0] | 0.4941 / 0.6304 | 0.955 |
| Hybrid MLP + quantum | 14.011 | 3.743 | 2.501 | +11.71% [+3.0, +22.0] | +3.8% [-2.0, +10.3] | 0.0929 / 0.4586 | 0.955 |
| Hybrid GRU + quantum | 14.102 | 3.755 | 2.486 | +11.13% [+1.3, +20.4] | +4.4% [-1.4, +12.0] | 0.0917 / 0.4586 | 0.955 |

### S&P 500 volatility, next month

279 test months, 2000-02 to 2023-04. Classical reference: Linear / logistic regression.

| Model | Loss | Root loss | MAE | Skill vs naive [95%] | vs classical [family-wise] | DM p / Holm | MCS p |
|---|---|---|---|---|---|---|---|
| Naive rule | 0.17529 | 0.4187 | 0.3266 | +0.00% [+0.0, +0.0] | +25.4% [+2.5, +56.6] | 0.0093 / 0.0650 | 0.100 |
| Linear / logistic regression | 0.13979 | 0.3739 | 0.2841 | +20.25% [+8.1, +32.3] | reference |  | 0.880 |
| Kernel ridge (RBF) | 0.14004 | 0.3742 | 0.2846 | +20.11% [+8.0, +32.4] | +0.2% [-6.1, +7.9] | 0.9415 / 1.0000 | 0.880 |
| Neural network (MLP) | 0.13498 | 0.3674 | 0.2815 | +23.00% [+13.3, +31.6] | -3.4% [-13.9, +5.9] | 0.3306 / 1.0000 | 1.000 |
| Recurrent network (GRU) | 0.13502 | 0.3675 | 0.2764 | +22.97% [+11.7, +34.0] | -3.4% [-9.2, +3.5] | 0.1348 / 0.8087 | 0.991 |
| Convolutional network | 0.13988 | 0.374 | 0.2842 | +20.20% [+6.3, +32.1] | +0.1% [-6.9, +8.8] | 0.9808 / 1.0000 | 0.880 |
| Variational quantum circuit | 0.21171 | 0.4601 | 0.3505 | -20.78% [-69.4, +11.6] | +51.5% [+17.2, +116.0] | 0.0043 / 0.0387 | 0.029 |
| Quantum kernel ridge | 0.17624 | 0.4198 | 0.3198 | -0.54% [-31.3, +23.6] | +26.1% [+4.6, +58.6] | 0.0073 / 0.0584 | 0.100 |
| Hybrid MLP + quantum | 0.15571 | 0.3946 | 0.3 | +11.17% [-13.8, +28.2] | +11.4% [-2.3, +40.7] | 0.1559 / 0.8087 | 0.284 |
| Hybrid GRU + quantum | 0.1383 | 0.3719 | 0.28 | +21.10% [+7.8, +33.3] | -1.1% [-8.3, +8.1] | 0.7140 / 1.0000 | 0.880 |

### Market excess return, next month

320 test months, 2000-02 to 2026-09. Classical reference: Naive rule. The market's excess return was positive in 62.2% of test months.

| Model | Loss | Root loss | MAE | Skill vs naive [95%] | vs classical [family-wise] | DM p / Holm | MCS p | Sign right |
|---|---|---|---|---|---|---|---|---|
| Naive rule | 20.401 | 4.517 | 3.434 | +0.00% [+0.0, +0.0] | reference |  | 0.978 | 62.2% |
| Linear / logistic regression | 20.335 | 4.509 | 3.427 | +0.32% [-0.6, +1.3] | -0.3% [-1.8, +0.9] | 0.4960 / 1.0000 | 1.000 | 62.2% |
| Kernel ridge (RBF) | 20.359 | 4.512 | 3.417 | +0.21% [-0.7, +1.5] | -0.2% [-1.7, +1.1] | 0.6850 / 1.0000 | 0.978 | 62.5% |
| Neural network (MLP) | 21.114 | 4.595 | 3.443 | -3.49% [-5.8, -0.8] | +3.5% [-0.4, +7.7] | 0.0154 / 0.1076 | 0.081 | 61.6% |
| Recurrent network (GRU) | 21.016 | 4.584 | 3.431 | -3.01% [-5.4, +0.3] | +3.0% [-1.4, +7.1] | 0.0607 / 0.3642 | 0.130 | 60.9% |
| Convolutional network | 20.667 | 4.546 | 3.443 | -1.30% [-1.9, -0.3] | +1.3% [-0.0, +2.5] | 0.0109 / 0.0874 | 0.130 | 61.8% |
| Variational quantum circuit | 21.697 | 4.658 | 3.542 | -6.35% [-10.6, -2.4] | +6.3% [+0.4, +13.8] | 0.0086 / 0.0772 | 0.081 | 56.4% |
| Quantum kernel ridge | 20.421 | 4.519 | 3.446 | -0.10% [-1.5, +1.4] | +0.1% [-2.1, +2.1] | 0.8939 / 1.0000 | 0.978 | 61.9% |
| Hybrid MLP + quantum | 20.383 | 4.515 | 3.41 | +0.09% [-1.7, +1.9] | -0.1% [-2.7, +2.5] | 0.9196 / 1.0000 | 0.978 | 61.9% |
| Hybrid GRU + quantum | 20.452 | 4.522 | 3.425 | -0.25% [-0.9, +0.7] | +0.2% [-0.9, +1.4] | 0.5434 / 1.0000 | 0.853 | 62.2% |

## 6. Does the verdict survive a different analysis?

Verdict against the classical reference: **B** better, W worse, · no detectable difference. Block 3 to 24 are the moving-block bootstrap with that block length and 100,000 resamples; Diebold-Mariano uses a Newey-West variance (lag 11), the Harvey-Leybourne-Newbold correction and Holm's adjustment; 10 seeds averages ten fits instead of three; yearly refit re-estimates every model every 12 months on all data then available.

### Recession, 6 months ahead

| Model | recorded run | block 3 | block 6 | block 12 | block 24 | Diebold-Mariano | 10 seeds | yearly refit |
|---|---|---|---|---|---|---|---|---|
| Naive rule | · | · | · | · | · | · | · | · |
| Linear / logistic regression | · | W | · | · | · | · | · | · |
| Neural network (MLP) | · | · | · | · | · | · | · | W |
| Recurrent network (GRU) | · | · | · | · | · | · | · | W |
| Convolutional network | · | · | · | · | · | · | · | · |
| Variational quantum circuit | · | · | · | · | · | · | · | · |
| Quantum kernel ridge | · | · | · | · | · | · | · | W |
| Hybrid MLP + quantum | · | · | · | · | · | · | · | W |
| Hybrid GRU + quantum | · | W | · | · | · | · | · | W |

### Inflation, next month

| Model | recorded run | block 3 | block 6 | block 12 | block 24 | Diebold-Mariano | 10 seeds | yearly refit |
|---|---|---|---|---|---|---|---|---|
| Naive rule | W | W | W | W | W | · | W | · |
| Linear / logistic regression | W | · | · | W | W | · | W | · |
| Neural network (MLP) | · | · | · | · | · | · | · | **B** |
| Recurrent network (GRU) | · | · | · | · | · | · | W | · |
| Convolutional network | · | · | · | · | · | · | · | · |
| Variational quantum circuit | W | · | · | · | · | · | W | · |
| Quantum kernel ridge | · | · | · | · | · | · | · | · |
| Hybrid MLP + quantum | · | · | · | · | · | · | · | · |
| Hybrid GRU + quantum | · | · | · | · | · | · | W | · |

### S&P 500 volatility, next month

| Model | recorded run | block 3 | block 6 | block 12 | block 24 | Diebold-Mariano | 10 seeds | yearly refit |
|---|---|---|---|---|---|---|---|---|
| Naive rule | W | W | W | W | W | · | W | W |
| Kernel ridge (RBF) | · | · | · | · | · | · | · | · |
| Neural network (MLP) | · | · | · | · | · | · | · | · |
| Recurrent network (GRU) | · | · | · | · | · | · | · | · |
| Convolutional network | · | · | · | · | · | · | · | · |
| Variational quantum circuit | W | W | W | W | W | W | W | W |
| Quantum kernel ridge | W | W | W | W | W | · | W | W |
| Hybrid MLP + quantum | · | · | · | · | · | · | · | · |
| Hybrid GRU + quantum | · | · | · | · | · | · | · | · |

### Market excess return, next month

| Model | recorded run | block 3 | block 6 | block 12 | block 24 | Diebold-Mariano | 10 seeds | yearly refit |
|---|---|---|---|---|---|---|---|---|
| Linear / logistic regression | · | · | · | · | · | · | · | · |
| Kernel ridge (RBF) | · | · | · | · | · | · | · | · |
| Neural network (MLP) | · | · | · | · | W | · | W | W |
| Recurrent network (GRU) | · | · | · | · | · | · | · | · |
| Convolutional network | W | W | · | · | · | · | · | · |
| Variational quantum circuit | W | W | W | W | · | · | · | · |
| Quantum kernel ridge | · | · | · | · | · | · | · | · |
| Hybrid MLP + quantum | · | · | · | · | · | · | · | · |
| Hybrid GRU + quantum | · | · | · | · | · | · | · | · |

### Yearly refit, against the strongest classical model of that analysis

Refitting can change which classical model is strongest, so each advanced model is also compared with the classical model that had the lowest test loss under yearly refit. Picking it on the test months favours the classical side.

| Problem | Strongest classical | Verdict | Advanced models |
|---|---|---|---|
| Recession, 6 months ahead | Naive rule | better | none |
| Recession, 6 months ahead | Naive rule | worse | Neural network (MLP), Recurrent network (GRU), Variational quantum circuit, Quantum kernel ridge, Hybrid MLP + quantum, Hybrid GRU + quantum |
| Inflation, next month | Linear / logistic regression | better | none |
| Inflation, next month | Linear / logistic regression | worse | Quantum kernel ridge |
| S&P 500 volatility, next month | Linear / logistic regression | better | none |
| S&P 500 volatility, next month | Linear / logistic regression | worse | Variational quantum circuit, Quantum kernel ridge |
| Market excess return, next month | Linear / logistic regression | better | none |
| Market excess return, next month | Linear / logistic regression | worse | Neural network (MLP) |

### The same, refitting every year: skill against the naive rule

| Model | Recession, 6 months ahead (15 refits) | Inflation, next month (19 refits) | S&P 500 volatility, next month (24 refits) | Market excess return, next month (27 refits) |
|---|---|---|---|---|
| Naive rule | +0.0% → +0.0% | +0.0% → +0.0% | +0.0% → +0.0% | +0.0% → +0.0% |
| Linear / logistic regression | -90.4% → -34.3% | +10.9% → +16.1% | +20.3% → +23.6% | +0.3% → +0.3% |
| Kernel ridge (RBF) | +1.4% → -7.2% | +14.9% → +1.7% | +20.1% → +22.8% | +0.2% → +0.2% |
| Neural network (MLP) | -39.4% → -110.0% | +10.9% → +17.2% | +23.0% → +22.2% | -3.5% → -3.8% |
| Recurrent network (GRU) | -13.2% → -58.9% | +10.8% → +8.1% | +23.0% → +22.8% | -3.0% → -2.2% |
| Convolutional network | -4.1% → -29.2% | +13.0% → +14.6% | +20.2% → +23.0% | -1.3% → -1.3% |
| Variational quantum circuit | +0.4% → -38.0% | +0.3% → +0.3% | -20.8% → -14.3% | -6.3% → -2.5% |
| Quantum kernel ridge | -0.9% → -61.3% | +10.5% → -53.8% | -0.5% → +1.1% | -0.1% → +0.7% |
| Hybrid MLP + quantum | +6.0% → -64.7% | +11.7% → +8.4% | +11.2% → +14.9% | +0.1% → -1.2% |
| Hybrid GRU + quantum | -13.3% → -47.8% | +11.1% → +9.4% | +21.1% → +22.3% | -0.2% → -1.2% |

Each cell reads: fitted once → refitted every year.

### First and second half of each test period: skill against the naive rule

| Model | Recession, 6 months ahead | Inflation, next month | S&P 500 volatility, next month | Market excess return, next month |
|---|---|---|---|---|
| Naive rule | +0.0% / +0.0% | +0.0% / +0.0% | +0.0% / +0.0% | +0.0% / +0.0% |
| Linear / logistic regression | -2.1% / -587.1% | +11.8% / +9.0% | +10.3% / +25.1% | +1.1% / -0.7% |
| Kernel ridge (RBF) | +2.1% / -2.2% | +14.2% / +16.6% | +9.0% / +25.6% | +0.6% / -0.3% |
| Neural network (MLP) | +32.7% / -445.1% | +12.3% / +8.0% | +13.0% / +27.9% | -2.8% / -4.3% |
| Recurrent network (GRU) | -0.7% / -83.4% | +11.2% / +9.9% | +16.9% / +25.9% | -2.0% / -4.3% |
| Convolutional network | -4.8% / -0.3% | +11.5% / +16.4% | +5.8% / +27.3% | -1.5% / -1.1% |
| Variational quantum circuit | +8.0% / -42.1% | +12.2% / -25.7% | -72.3% / +4.4% | -4.7% / -8.4% |
| Quantum kernel ridge | -1.0% / -0.6% | +11.1% / +9.2% | -28.9% / +13.3% | +0.5% / -0.9% |
| Hybrid MLP + quantum | +13.7% / -37.7% | +10.4% / +14.5% | -14.3% / +23.6% | +0.2% / -0.0% |
| Hybrid GRU + quantum | -4.1% / -64.7% | +10.2% / +13.1% | +10.4% / +26.3% | -0.6% / +0.1% |

## 7. Does the quantum part help?

Each quantum-containing model minus its classical control, in the problem's loss units (negative favours the quantum part). Intervals are at 98.75% (four comparisons per problem).

| Problem | Comparison | Recorded verdict | 3 seeds | 10 seeds | Yearly refit |
|---|---|---|---|---|---|
| Recession, 6 months ahead | Variational quantum circuit vs a small network on the same 4 inputs | no detectable difference | -0.01685 [-0.07334, +0.01185] | -0.0131 [-0.07388, +0.0226] | -0.0003817 [-0.02879, +0.0269] |
| Recession, 6 months ahead | Quantum kernel ridge vs an RBF kernel on the same 4 inputs | no detectable difference | +0.006726 [-0.001858, +0.02093] | +0.006726 [-0.001877, +0.02105] | +0.03973 [+0.004385, +0.1012] |
| Recession, 6 months ahead | Hybrid MLP + quantum vs its classical twin | no detectable difference | -0.03464 [-0.125, +0.005808] | -0.03021 [-0.1058, +0.0104] | -0.03549 [-0.1077, +0.01217] |
| Recession, 6 months ahead | Hybrid GRU + quantum vs its classical twin | no detectable difference | +0.002874 [-0.02237, +0.01905] | +0.002002 [-0.003592, +0.008986] | +0.002055 [-0.0121, +0.0123] |
| Inflation, next month | Variational quantum circuit vs a small network on the same 4 inputs | no detectable difference | +1.303 [-0.6653, +4.44] | +1.551 [-0.4421, +4.319] | +0.3109 [-3.298, +3.825] |
| Inflation, next month | Quantum kernel ridge vs an RBF kernel on the same 4 inputs | no detectable difference | -0.4205 [-5.279, +2.241] | -0.4205 [-5.335, +2.366] | -6.52 [-30.89, +4.464] |
| Inflation, next month | Hybrid MLP + quantum vs its classical twin | no detectable difference | -0.2345 [-0.9141, +0.3313] | -0.4129 [-0.997, +0.148] | +0.2391 [-0.6667, +1.041] |
| Inflation, next month | Hybrid GRU + quantum vs its classical twin | no detectable difference | -0.07489 [-0.5135, +0.2989] | +0.1848 [-0.7175, +1.04] | -0.09831 [-0.9103, +0.5942] |
| S&P 500 volatility, next month | Variational quantum circuit vs a small network on the same 4 inputs | the quantum part hurts | +0.03751 [+0.00612, +0.09412] | +0.03751 [+0.008621, +0.08954] | +0.02661 [+0.005243, +0.0518] |
| S&P 500 volatility, next month | Quantum kernel ridge vs an RBF kernel on the same 4 inputs | no detectable difference | +0.004201 [-0.001471, +0.01344] | +0.004201 [-0.001369, +0.01345] | +0.004357 [-0.003389, +0.01993] |
| S&P 500 volatility, next month | Hybrid MLP + quantum vs its classical twin | no detectable difference | -0.009241 [-0.02156, +0.0103] | -0.0009061 [-0.007073, +0.008519] | +0.006437 [-0.006686, +0.029] |
| S&P 500 volatility, next month | Hybrid GRU + quantum vs its classical twin | no detectable difference | -0.0029 [-0.01242, +0.008846] | -0.002662 [-0.009453, +0.004912] | +0.0006378 [-0.005521, +0.006997] |
| Market excess return, next month | Variational quantum circuit vs a small network on the same 4 inputs | no detectable difference | +0.4218 [-0.6145, +1.676] | -0.1029 [-0.7093, +0.448] | +0.2806 [-0.361, +0.9249] |
| Market excess return, next month | Quantum kernel ridge vs an RBF kernel on the same 4 inputs | no detectable difference | -0.1791 [-0.4809, +0.1162] | -0.1791 [-0.4802, +0.1035] | +0.01515 [-0.3342, +0.4738] |
| Market excess return, next month | Hybrid MLP + quantum vs its classical twin | the quantum part helps | -1.181 [-1.97, -0.4485] | -0.8139 [-1.389, -0.2341] | -0.4774 [-1.246, +0.3059] |
| Market excess return, next month | Hybrid GRU + quantum vs its classical twin | no detectable difference | -0.05867 [-0.4644, +0.3362] | -0.1595 [-0.396, +0.08937] | +0.1777 [-0.1577, +0.5867] |

## 8. What this does not show

- "No detectable difference" is not "equally good": section 4 gives the smallest improvement each test could have seen.
- Four simulated qubits without noise. Nothing about quantum hardware or larger circuits.
- Small networks with a small, equal tuning budget.
- Latest revisions of the data, not what a forecaster saw at the time. The inflation problem treats month t's CPI as known when forecasting month t+1, although it is published about two weeks into month t+1 (the same for every model).
- These test periods had been read by earlier studies here: exploratory, not confirmatory.
- Checked by the same author and AI assistant that wrote the arena. The independent parts are other people's software (scikit-learn, PennyLane) and the publishers' data.

## 9. Reproduce

```bash
python -m prometheus.orchestration.model_arena_run --output docs/arena/results.json
python tools/validate_model_arena.py data --sources DIR     # see the tool's docstring
python tools/validate_model_arena.py reproduce --sources DIR
python tools/validate_model_arena.py statistics
python tools/validate_model_arena.py seeds
python tools/validate_model_arena.py controls
python tools/validate_model_arena.py expanding --task recession   # and the other three
python tools/report_model_arena.py
```
