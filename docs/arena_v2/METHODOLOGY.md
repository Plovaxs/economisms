# Model arena v2: methodology

[PROTOCOL.md](PROTOCOL.md) is what was decided before the results; this file says how the code does it. Where the two
differ, the amendment table of the protocol records the change and when it was made.

## The pipeline

```mermaid
flowchart TB
    D["data: arena_v2_data/ (SHA-256 checked) and the first arena's snapshots"] --> P["problems.py<br/>one shape for every problem"]
    P --> Dev["problems.development()<br/>test samples removed, series cut before the first test target"]
    Dev --> S["search: every model, validation loss only"]
    S --> F["manifests/selection/*.json"]
    F --> C["champions: C, D, H named from validation losses<br/>manifests/champions.json"]
    C --> E["evaluate: refit with seeds 0-4, predict test"]
    E --> R["report: losses, comparisons, costs"]
    R --> G["figures and documents, generated from the result files"]
```

| Stage | Command | What it may read |
| --- | --- | --- |
| Search | `python -m prometheus.arena.v2 search` | training and validation samples |
| Name the compared models | `python -m prometheus.arena.v2 champions` | validation losses |
| Evaluate | `python -m prometheus.arena.v2 evaluate` | test samples; refuses without the two files above |
| Report | `python -m prometheus.arena.v2 report` | predictions |
| Secondary experiments | `python -m prometheus.arena.v2.extensions both` | as protocol section 6 |

A search is handed a problem object from which the test period has been removed, not a flag telling it not to look. A test
in [test_arena_v2.py](../../tests/unit/test_arena_v2.py) changes every number of the test period and checks that nothing
the search can see changes.

## Timing of information

A forecast for month t+1 is made with everything known at the end of month t: the window of channels ending at t, the
series' own past, and the calendar month of t+1. Publication lags and data revisions are **not** modelled (see
[DATASET_INVENTORY.md](DATASET_INVENTORY.md)). On the recession problem the target is six months ahead, and the split
purges training samples whose target falls inside the next period, as in the first arena.

## Scaling

Per series, from training samples only: each input channel is centred and divided by its standard deviation; the target,
and the channel that holds past values of the target, use the target's own training mean and standard deviation. Calendar
channels are left as sine and cosine. Principal components for the quantum-only models are fitted on training samples.

## The loss

Squared error divided by the series' training variance, averaged over the series of a panel in each target month (Brier
score for the recession problem). The same function scores the validation samples in the search and the test samples in
the report ([measures.py](../../src/prometheus/arena/v2/measures.py)). A model with random initialisation is fitted five
times and its loss is the average of the five losses; the loss of the average forecast is reported beside it.

## Comparisons

Differences of the monthly loss are resampled in moving blocks of 12 months, 20,000 times
([statistics.py](../../src/prometheus/arena/v2/statistics.py)). Six comparisons are pre-specified and corrected together by
Holm's method. "Equivalent" needs the 90% interval inside ±2% of the reference's loss; a difference that is merely not
significant is called inconclusive. The Diebold-Mariano test with the Harvey-Leybourne-Newbold correction and the Model
Confidence Set are computed by the separately written functions of the first arena's check
([inference.py](../../src/prometheus/arena/inference.py)).

## Verification

[verification.py](../../src/prometheus/arena/v2/verification.py) runs before any result counts; its output is
[results/verification.json](results/verification.json) and the reading of it is in
[IMPLEMENTATION_AUDIT.md](IMPLEMENTATION_AUDIT.md) and [QUANTUM_VALIDATION.md](QUANTUM_VALIDATION.md).

## Reproducing

```bash
uv sync --locked --all-extras --group build --group research
python -m prometheus.arena.v2.verification          # checks
python -m prometheus.arena.v2 search                # hours; resumes where it stopped
python -m prometheus.arena.v2 champions
python -m prometheus.arena.v2 evaluate
python -m prometheus.arena.v2 report
python -m prometheus.arena.v2.extensions both
python -m prometheus.arena.v2.figures
python -m prometheus.arena.v2.documents
```

A job whose output file exists is skipped, so delete `docs/arena_v2/manifests/` and `arena_v2_work/` to run from nothing.
Each job runs on one CPU thread with fixed seeds. Exact bit-for-bit equality across different machines is not promised.
