# Model arena: protocol

**Question.** Do more advanced models really make better economic predictions? The arena compares
classical, deep-learning, quantum-only and hybrid quantum-classical models on the same problems, with
the same data, the same split, the same tuning budget and one decision rule.

**Status.** Written on 16 December 2026, before the arena had been run on any of its test samples.
It is **exploratory, not confirmatory**: earlier studies in this repository have read these periods,
and one person wrote both the rules and the code, with AI assistance. It binds what the first run
reports; a later change to it is a deviation and is listed at the end. It has nothing to do with the
frozen [confirmatory protocol](./CONFIRMATORY_PROTOCOL.md) and reads none of its data.

## The four problems

All are monthly, one chronological split each. An input uses only months up to the decision month; a
training or validation sample whose target month falls in the next period is dropped; inputs are
standardised with training statistics only.

| Task | Predict | Inputs (past months) | Naive rule | Train / validation / test | Loss |
|---|---|---|---|---|---|
| Recession | NBER recession in 6 months | 6 × GDP, claims, fed funds, M2, NASDAQ growth | training base rate | to 2000 / 2001-2007 / 2008- | Brier score |
| Inflation | next month's annualised CPI inflation | 12 × inflation | mean of last 12 months | to 1994 / 1995-2004 / 2005- | squared error |
| Volatility | next month's log realised volatility of the S&P 500 | 12 × (log volatility, return) | last month's value | to 1979 / 1980-1999 / 2000- | squared error |
| Market return | next month's market excess return | 12 × Fama-French Mkt-RF, SMB, HML, RF | mean of all past months | to 1979 / 1980-1999 / 2000- | squared error |

## The models

| Family | Competing models | Control (does not compete) |
|---|---|---|
| Classical | naive rule; linear or logistic regression; RBF kernel ridge | |
| Deep learning | MLP; GRU; 1-D convolutional network | |
| Quantum only | variational circuit (data re-uploading); quantum kernel ridge | small network, and RBF kernel, on the same four inputs |
| Hybrid | MLP + quantum layer; GRU + quantum layer | the same network with a classical layer where the circuit was |

Quantum-only models and their controls read four principal components (fitted on training data).
Circuits have four qubits and are simulated exactly.

**Budget, identical for every trained network:** learning rates 0.03, 0.01 and 0.003; at most 300
epochs with patience 30; weight decay 0.0001; three seeds. Kernel methods: 5 widths × 5 penalties.
Linear and logistic: a penalty grid. Every choice is made on validation loss.

## Decision rule

1. The **reference** of a task is the classical model with the lowest validation loss.
2. Each other competing model's test loss (averaged over seeds, sample by sample) minus the
   reference's gets a moving-block bootstrap interval: 12-month blocks, 5,000 resamples, confidence
   1 - 0.05/(number of comparisons in the task).
3. **Better** means the whole interval is below zero, **worse** above zero, otherwise **no detectable
   difference**.
4. A family is represented by its model with the lowest **validation** loss, never its best test loss.
5. **Does the quantum part help?** Each quantum-containing model minus its control, same method,
   confidence 1 - 0.05/4.

## Predictions, written before the run

- **A1.** On no task is the deep-learning family's model *better* than the classical reference.
- **A2.** On no task is the quantum-only family's model *better* than the classical reference.
- **A3.** On no task is the hybrid family's model *better* than the classical reference.
- **A4.** In none of the 16 model-and-control comparisons does *the quantum part help*.

"Not better" is not "equally good": with test periods of 175 to 320 months, small real differences
can go undetected, and the report gives every interval.

## Running it

```bash
econosim modelarena --output evidence.json          # or the Model Arena lab in either front door
python -m prometheus.orchestration.model_arena_run --output docs/arena/results.json   # the recorded run
```

## Deviations

None: the rule above and the recorded run are unchanged.

Checks and second analyses added **after** the first result had been seen (other block lengths, Diebold-Mariano, a Model
Confidence Set, ten seeds, a yearly refit, positive and placebo controls) are reported separately in
[arena/VALIDATION.md](./arena/VALIDATION.md). They test the result; they do not replace the rule.
