# Model arena v2: implementation audit

Were the deep-learning and hybrid implementations right? Two audits: of the first arena's code, and of the second
arena's. Both read training and validation samples only.

## First arena

Code under [src/prometheus/arena/](../../src/prometheus/arena/), unchanged by this study. Numbers from
[audit_v1.py](../../src/prometheus/arena/v2/audit_v1.py):
[v1_implementation_audit.json](results/v1_implementation_audit.json) and
[v1_training_audit.json](results/v1_training_audit.json).

### The formulas are right

| Component | Check | Result |
| --- | --- | --- |
| MLP, GRU, 1-D CNN, VQC, hybrid MLP, hybrid GRU, three controls | gradients against central differences, double precision, all four tasks | agree to 6 × 10⁻¹⁰ |
| The six MLP, GRU, CNN and hybrid networks | fit 16 training inputs to chosen targets | all below 0.01 (mean squared error or cross-entropy) |
| VQC and the small controls | the same | several stay above 0.1: they hold few parameters (29-31), or four bounded features |
| Ridge and RBF kernel ridge | against scikit-learn | agree to 2 × 10⁻¹³ |
| Logistic regression | against scikit-learn | agrees to 2 × 10⁻⁵ (optimiser tolerance) |
| Quantum kernel | against PennyLane | agrees to 7 × 10⁻⁷ (single precision) |

### The training was not adequate everywhere

The first arena makes **one weight update an epoch**, on the whole training set. With patience 30 a network can be kept
after very few updates.

| Task | Model | Untrained | One update an epoch (kept at update) | Mini-batches of 64 (kept at update) |
| --- | --- | --- | --- | --- |
| inflation | MLP | 4.73 | 4.61 (2) | 4.79 (45) |
| inflation | GRU | 10.75 | 4.94 (3) | **4.32** (666) |
| inflation | hybrid GRU | 7.83 | 4.74 (28) | **4.44** (261) |
| inflation | VQC | 4.58 | 4.57 (1) | 4.59 (9) |
| recession | MLP | 0.213 | 0.026 (23) | 0.016 (28) |
| recession | twin of the GRU hybrid | 0.282 | 0.060 (300, the limit) | 0.019 (204) |
| market return | MLP | 20.42 | 21.03 (1) | 20.62 (50) |

Validation losses, seed 0, best of the three learning rates. On volatility the two ways end within 2% of each other for
most models. On market return nothing improves much on an untrained network either way: there is little to learn.

**So:** part of the first arena's deep-learning shortfall on inflation was a training choice, not the models. This is a
validation-period statement; what it does to test losses is measured in the exploratory track.

Two other limits of the first arena: its recession validation period contains a single recession (2001), so choosing a
setting there says little about 2008 and 2020; and it searched three learning rates and nothing else.

## Second arena

Numbers from [results/verification.json](results/verification.json).

| Check | Result |
| --- | --- |
| Gradients of all 29 networks against central differences | largest error 8 × 10⁻¹⁰ |
| Every network fits 16 random targets | all below 0.01 except DeepAR (0.06, trained by likelihood) |
| Circuit against PennyLane, parameter-shift rule | see [QUANTUM_VALIDATION.md](QUANTUM_VALIDATION.md) |
| GARCH recursions against the `arch` library | one-step variances equal to 2 × 10⁻¹⁵ |
| Leakage: change every test-period number | nothing the search can see changes |
| Pure-noise control | every model scores 1.00-1.03 of the variance: none finds what is not there |

### Positive controls

Panels with a known signal; loss as a share of the variance, one fixed setting per model. The "oracle" forecasts with the
true function.

| | linear AR | seasonal (lag 12) | interaction of two series | threshold regime |
| --- | --- | --- | --- | --- |
| oracle | 0.72 | 0.44 | 0.54 | 0.83 |
| ridge | 0.74 | 0.48 | 0.92 | 1.14 |
| XGBoost | 0.77 | 0.51 | 0.61 | 0.86 |
| deep networks | 0.73-0.81 | 0.47-0.59 | 0.59-0.70 | 0.81-0.93 |
| hybrids | 0.75-0.78 | 0.48-0.56 | 0.60-0.64 | 0.83-0.88 |

Two networks fail one control each, both by design and left so:

- **Vanilla RNN, seasonal: 0.84.** It does not carry a value across eleven steps (vanishing gradient).
- **PatchTST, interaction: 0.88.** It encodes each channel separately, so it cannot multiply two of them.

### Defects the controls found, and their fixes

All gradient checks passed while these were present. All were fixed before any search.

| Defect | Symptom | Fix |
| --- | --- | --- |
| Transformer without a final normalisation, feeding the hybrid's `tanh` | hybrid transformer 1.26 on the seasonal control; every angle saturated within three epochs | final LayerNorm; normalise before the projection |
| Dilated CNN whose receptive field (7) was shorter than its window (12) | 1.28 on the seasonal control; month 12 was never read | layers added until the field spans the window |
| Borrowed state-space block starting with almost no memory | selective variant 1.28 on the seasonal control | initial step size 0.1 |

The last block is also used by the model zoo ([forecasting.py](../../src/prometheus/modelzoo/forecasting.py)); its
recorded findings are not changed by this study, and its Mamba-style row should be read with this in mind.
