# Model arena v2: reply to the supervisor's feedback

Research evidence only. Nothing here is a forecasting product or investment advice, and the repository's
research-only NO-GO status is unchanged.

The feedback asked which classical and deep-learning models are used, what the networks look like, how the quantum
part is combined with them, whether the datasets are good and comparable, what the basic forecasting rule is, and
said that networks usually do better than classical models, so the deep-learning and hybrid implementations should be
rechecked. This file answers each point and then lists every requirement of the second study with a status, the code
that does it and the file that shows it.

Status words: **VERIFIED** (done, and a check that could have failed was run), **PARTIALLY VERIFIED** (done in part, or
checked only as far as stated), **NOT VERIFIED** (not done, or not checked), **BLOCKED** (cannot be done here, and
why).

## The answers

### 1. Which classical and which deep-learning models?

| Kind | Models |
| --- | --- |
| Basic rules (the "basic forecasting rule", see 5) | persistence, seasonal naive, expanding mean, mean of the last 12 months, base rate (recession), zero (returns) |
| Econometric | AR, ARIMA, SARIMA, ARIMAX, VAR, exponential smoothing, GARCH, EGARCH, GJR-GARCH, HAR-RV, logit, probit (per problem, see [DATASET_INVENTORY.md](DATASET_INVENTORY.md)) |
| Classical machine learning (11) | ridge, lasso, elastic net, random forest, extra trees, gradient boosting, XGBoost, LightGBM, CatBoost, SVR, kernel ridge |
| Classical on four components (3) | ridge, XGBoost and an MLP on the same four principal components the circuit-only models see |
| Deep learning (22) | MLP, deep MLP, residual MLP, N-BEATS, N-HiTS, RNN, GRU, LSTM, bidirectional GRU, stacked GRU, stacked LSTM, CNN, dilated CNN, TCN, CNN-GRU, CNN-LSTM, Transformer, PatchTST, TFT, DeepAR, S4D, selective state-space (Mamba-like) |
| Quantum only (2) | variational quantum circuit (VQC), quantum kernel |
| Hybrid (6, each with 4 controls) | a deep encoder, then a quantum circuit: MLP, GRU, LSTM, CNN, TCN or Transformer in front of the circuit |

Every network is a **reduced implementation written for this study**; none reproduces a published model or its training
recipe ([MODEL_ARCHITECTURES.md](MODEL_ARCHITECTURES.md), first section).

### 2. What do the deep architectures look like?

[MODEL_ARCHITECTURES.md](MODEL_ARCHITECTURES.md) lists every network layer by layer (module, type, output shape,
parameters) for the setting the search chose, read off the code by running it, so it cannot drift from the code. The
common choices (loss, optimiser, learning-rate range, batch sizes, gradient clipping, early stopping) are in its first
table.

### 3. How are deep learning and quantum combined?

One way, the same for all six hybrids: the deep network is an **encoder** that turns the window into a vector; a
projection with `tanh` turns that into rotation angles; a parameterised quantum circuit (exact state-vector simulation,
4 to 8 qubits) reads the angles and returns one expectation value per qubit; a linear head turns those into the
forecast. Everything is trained together by backpropagation through the simulated circuit.

```
window → encoder (MLP/GRU/LSTM/CNN/TCN/Transformer) → LayerNorm → linear → tanh → angles
       → RX embedding → L layers of Rot + CNOT → ⟨Z⟩ on each qubit → linear head → forecast
```

Four controls change only what sits between the projection and the head: the circuit frozen at random angles, a
classical layer of about as many parameters, nothing, and no projection at all. The question "does the circuit help?" is
the comparison of the trained circuit with those controls, not with the plain network.
See [QUANTUM_VALIDATION.md](QUANTUM_VALIDATION.md) for the circuit's conventions and checks.

### 4. Are the datasets good and comparable?

Three new panels, public and checksummed, all monthly, all with the same split rule for every model:

| Panel | Series | Source |
| --- | --- | --- |
| N1 inflation | 18 countries, CPI growth | Bank for International Settlements, long consumer price series |
| N2 volatility, N3 excess return | 3 regions and 12 US industry portfolios | Kenneth R. French Data Library, daily returns |
| E (exploratory) | US recession, inflation, S&P 500 volatility, US market return | the first arena's four problems, unchanged |

What they are **not**: they are not the standard deep-learning forecasting benchmarks (M4, ETT, electricity, traffic),
which are not economic and were not used, and they are not point-in-time (every series is the latest revision). The
vintage sources that would give point-in-time macro data (FRED, ALFRED) were not reachable from this machine, and the
IMF refused (HTTP 403). [DATASET_INVENTORY.md](DATASET_INVENTORY.md) lists every source considered and the outcome.

### 5. What is the basic forecasting rule?

For each problem, the basic rule with the lowest **validation** loss is the reference for "skill"
(skill = 1 − the model's test loss / the rule's test loss). On the pre-specified panels: seasonal naive for inflation
(the value of the same month a year earlier), persistence for volatility (next month equals this month), expanding
mean for excess return. A model that does not beat this rule has learnt nothing the rule did not already know.

### 6. Were the deep-learning and hybrid implementations right?

Checked, and real defects were found: three in this study's own code before any search, and one training choice in the
first arena. See [IMPLEMENTATION_AUDIT.md](IMPLEMENTATION_AUDIT.md).

- The gradients of all 29 networks agree with finite differences (largest error 8 × 10⁻¹⁰); every network can memorise
  16 random targets; networks solve positive controls with a known signal; pure noise is not "found" by any model.
- **Three defects were found by the controls and fixed before any search**, among them a hybrid transformer whose
  circuit angles all saturated. All the gradient checks passed while they were present.
- **The first arena under-trained its networks** (one weight update per epoch). That was a real reason for part of its
  deep-learning shortfall on inflation; this study trains with mini-batches.
- The circuit agrees with PennyLane to 10⁻¹⁵ in 216 cases and its gradient with the parameter-shift rule.

What this does not show: that no defect remains. A check can find a defect and cannot prove there is none.

### 7. "Neural networks usually do better than classical models"

Tested as a hypothesis, with the study built to try to show it ([RESULTS_AND_LIMITATIONS.md](RESULTS_AND_LIMITATIONS.md)):

- **No deep model was measurably better than the best classical model in any of the three pre-specified panels** (all
  three comparisons inconclusive); the best deep model was 4.4% less accurate (inflation), 1.3% more accurate
  (volatility) and 0.6% more accurate (returns), with intervals that include zero.
- **The circuit did not help**: against its classical-layer control one hybrid was significantly worse (inflation,
  +13.2%) and two were equivalent.
- More countries help the network on inflation (loss 0.598 to 0.500) but it does not overtake the SVR at 18.
- Whether a much larger tuning budget changes this is being tested (Track L, 300 draws for every searched model, 3,000
  for the classical machine-learning models). It was **running when this was written; its results are not here.**

## The requirements, one by one

| # | Requirement | Status | Code | Artifact |
| --- | --- | --- | --- | --- |
| 1 | The first arena stays immutable | **VERIFIED**: no change to its code or protocol since before the second study began (`git diff` of `src/prometheus/arena/*.py` and `docs/MODEL_ARENA_PROTOCOL.md` is empty) | [src/prometheus/arena/](../../src/prometheus/arena/) | [MODEL_ARENA_PROTOCOL.md](../MODEL_ARENA_PROTOCOL.md) |
| 2 | A versioned protocol before any new comparison | **VERIFIED**: written and committed before any v2 model code | — | [PROTOCOL.md](PROTOCOL.md) (amendment table, section 8) |
| 3 | Exploratory and pre-specified evidence kept apart | **VERIFIED**: track E (seen) and track N (new) are labelled in every result and table | [problems.py](../../src/prometheus/arena/v2/problems.py) | [results/](results/) (`evidence` field) |
| 4 | Models chosen from validation only; champions written before any test prediction | **VERIFIED**: the evaluation refuses to run without the selection files and the champions file, a test changes every test number and checks nothing a search can see changes; the champions were committed before the evaluation | [study.py](../../src/prometheus/arena/v2/study.py), [tests/unit/test_arena_v2.py](../../tests/unit/test_arena_v2.py) | [manifests/champions.json](manifests/champions.json) |
| 5 | Which classical and deep models | **VERIFIED** | [models.py](../../src/prometheus/arena/v2/models.py), [classical.py](../../src/prometheus/arena/v2/classical.py), [econometric.py](../../src/prometheus/arena/v2/econometric.py), [networks.py](../../src/prometheus/arena/v2/networks.py) | section 1 above |
| 6 | Architecture documentation | **VERIFIED**: generated from the code | [documents.py](../../src/prometheus/arena/v2/documents.py) | [MODEL_ARCHITECTURES.md](MODEL_ARCHITECTURES.md) |
| 7 | How deep learning and quantum are combined | **VERIFIED** | [networks.py](../../src/prometheus/arena/v2/networks.py) (`Hybrid`), [circuits.py](../../src/prometheus/arena/v2/circuits.py) | [QUANTUM_VALIDATION.md](QUANTUM_VALIDATION.md) |
| 8 | Quantum circuit correct | **VERIFIED** against PennyLane (216 cases) and the parameter-shift rule; exact simulation only | [verification.py](../../src/prometheus/arena/v2/verification.py) | [results/verification.json](results/verification.json) |
| 9 | Quantum advantage, noise, hardware | **BLOCKED**: no quantum hardware and no shot or noise model; at most 8 simulated qubits cannot show an advantage | — | [QUANTUM_VALIDATION.md](QUANTUM_VALIDATION.md) |
| 10 | Datasets, with provenance and checksums | **PARTIALLY VERIFIED**: three public panels with SHA-256 digests checked on every load; not point-in-time | [sources.py](../../src/prometheus/arena/v2/sources.py) | [DATASET_INVENTORY.md](DATASET_INVENTORY.md), `arena_v2_data/` |
| 11 | Real-time data vintages (FRED, ALFRED) | **BLOCKED**: unreachable from this machine on the day | — | [DATASET_INVENTORY.md](DATASET_INVENTORY.md) |
| 12 | The basic forecasting rule | **VERIFIED** | [problems.py](../../src/prometheus/arena/v2/problems.py) (`_basic_rules`), [report.py](../../src/prometheus/arena/v2/report.py) (`baseline_of`) | [tables/](tables/) |
| 13 | Deep-learning and hybrid implementations rechecked (v1 and v2) | **PARTIALLY VERIFIED**: gradient, memorisation, positive-control, noise and leakage checks pass; three defects found and fixed before the search; a check cannot prove there is no other defect | [verification.py](../../src/prometheus/arena/v2/verification.py), [audit_v1.py](../../src/prometheus/arena/v2/audit_v1.py) | [IMPLEMENTATION_AUDIT.md](IMPLEMENTATION_AUDIT.md) |
| 14 | A hyperparameter search with a stated budget, equal across models | **VERIFIED** for 30 draws per model (339 searches, none failed) | [study.py](../../src/prometheus/arena/v2/study.py) | [HYPERPARAMETER_SEARCH.md](HYPERPARAMETER_SEARCH.md), [manifests/selection/](manifests/selection/) |
| 15 | A much larger search budget (does the budget explain the result?) | **PARTIALLY VERIFIED**: Track L is written into the protocol (section 9) and is running (300 draws for every searched model, 3,000 for classical machine learning); no Track L result is reported yet | [large.py](../../src/prometheus/arena/v2/large.py) | [PROTOCOL.md](PROTOCOL.md) section 9, [manifests/large_plan.json](manifests/large_plan.json) |
| 16 | Statistical comparison with the multiple-comparison correction written in advance | **VERIFIED**: six comparisons, paired block bootstrap, Holm, equivalence margin ±2% | [statistics.py](../../src/prometheus/arena/v2/statistics.py), [report.py](../../src/prometheus/arena/v2/report.py) | [STATISTICAL_ANALYSIS.md](STATISTICAL_ANALYSIS.md), [results/statistical_comparisons.json](results/statistical_comparisons.json) |
| 17 | Walk-forward and data-size robustness | **VERIFIED**: run once, results reported as they are (the circuit deficit in inflation shrinks and loses significance in the walk-forward) | [extensions.py](../../src/prometheus/arena/v2/extensions.py) | [results/walk_forward.json](results/walk_forward.json), [results/size_experiment.json](results/size_experiment.json) |
| 18 | Classification metrics (the recession problem), F1 included | **VERIFIED** as exploratory; F1 depends on one threshold chosen on a validation set with a single recession | [report.py](../../src/prometheus/arena/v2/report.py) (`classification`) | [results/classification_metrics.json](results/classification_metrics.json) |
| 19 | Computational cost | **PARTIALLY VERIFIED**: fit, search and inference time, parameters and peak memory measured; FLOPs and energy not measured; times were taken with other jobs running | [report.py](../../src/prometheus/arena/v2/report.py) (`costs`) | [COMPUTATIONAL_COST.md](COMPUTATIONAL_COST.md) |
| 20 | Negative, inconclusive and failed results kept | **VERIFIED**: one significant result against the quantum part, three inconclusive comparisons, no failed job hidden | — | [RESULTS_AND_LIMITATIONS.md](RESULTS_AND_LIMITATIONS.md) |
| 21 | Results and limits, in one place | **VERIFIED** | — | [RESULTS_AND_LIMITATIONS.md](RESULTS_AND_LIMITATIONS.md) |
| 22 | Web page | **VERIFIED**: the recorded result is on the Model Arena page, unit-tested and looked at in a real browser | [ArenaSecondStudy.tsx](../../frontend/src/pages/lab/ArenaSecondStudy.tsx) | [frontend/src/data/arena-v2.json](../../frontend/src/data/arena-v2.json) |
| 23 | Command line | **VERIFIED**: `econosim arena2` prints the recorded result and the research-only notice | [summary.py](../../src/prometheus/arena/v2/summary.py) | [tests/unit/test_arena_v2_summary.py](../../tests/unit/test_arena_v2_summary.py) |
| 24 | Desktop application | **NOT VERIFIED**: not built. The desktop's "Model arena" entry runs the first arena (minutes); the second study is 170 hours of computation, so only its recorded result could be shown there, and that was not done | [catalog.py](../../src/prometheus/desktop/catalog.py) | — |
| 25 | Tests | **VERIFIED** in the repository's suite, and the second arena's code is covered by tests that run its stages end to end on small synthetic problems | [tests/unit/test_arena_v2*.py](../../tests/unit/) | [TEST_EXECUTION_REPORT.md](TEST_EXECUTION_REPORT.md) |
| 26 | The confirmatory protocol and its data untouched | **VERIFIED**: the second study reads none of it, and cuts every panel at 2026-09, before the data the confirmatory protocol reserves | [sources.py](../../src/prometheus/arena/v2/sources.py) (`END_MONTH`) | [PROTOCOL.md](PROTOCOL.md) |
| 27 | Research-only NO-GO status preserved | **VERIFIED**: no document or interface of this study says otherwise | — | every document's first lines |
| 28 | Published models reproduced | **NOT VERIFIED**: the named architectures are reduced versions; a result here is not a verdict on the published model | [networks.py](../../src/prometheus/arena/v2/networks.py) | [MODEL_ARCHITECTURES.md](MODEL_ARCHITECTURES.md) |

## What is still open

1. **Track L** (rows 15): the results of the 300-draw and 3,000-draw searches. Until they are in, the statement "the
   tuning budget does not explain the result" is **not** made.
2. **The desktop application** (row 24).
3. **Point-in-time data and standard forecasting benchmarks** (rows 10 and 11), if the supervisor wants them: a
   different source than the ones reachable here.
4. **Out-of-sample after the study** (an idea, not started): scoring the champions on data published after the
   selection date. Only a few months would exist, so it could be descriptive only.
