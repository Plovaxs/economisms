# Regime split of the champions: rules written before computing (2026-12-26)

Research evidence only. This is item 85 of the to-do list in [README.md](README.md). The rules below
were written and committed **before** any regime-split number was computed. They are **exploratory**:
the Track L test predictions they reuse were read when L1-L9 and assignments version 2 were reported
(951dc7a, 3825f35). Nothing here changes a champion, a status or a decision.

## What is split

- **Problems**: the three N problems of Track L (`n1_inflation`, `n2_volatility`, `n3_return`).
- **Models**: per problem, the version 2 champion and the Track L role models C300, D300 and H300
  (`docs/arena_v2/manifests/champions_large.json`). Each is compared with the problem's basic rule.
  K300 is left out because the ablated models' predictions are not stored per model.
- **Losses**: the monthly test losses used for assignments version 2 (mean over seeds 0-4, mean over
  the samples of each month). Nothing is refitted.

## The three splits, each decided without looking at a model's losses

| Split | Months in the first group | Second group |
|---|---|---|
| S1 time | the first half of the test months (the earlier ⌊n/2⌋) | the later half |
| S2 turbulence | months whose turbulence exceeds the 80th percentile of turbulence over the **training** months | the other test months |
| S3 hard for the basic rule | the 20% of test months with the highest monthly loss of the **basic rule** (rounded up) | the other test months |

**Turbulence** of a month is the mean, over the samples whose target falls in that month, of
|target − the series' training median| divided by the sample's scale (`problems.scaled(...).scale`,
the same scale the loss uses). It reads the targets only, never a forecast. S3 reads the basic rule's
losses only, never a champion's.

## Statistics

For each problem, model, split and group: the relative difference of the model's mean monthly loss
from the basic rule's over that group's months (negative: the model is more accurate), and a 90%
interval from the moving-block bootstrap used elsewhere (`arena.v2.statistics.compare`, block 12,
applied to the group's months in time order; months of a group need not be adjacent, so the interval
is approximate). Groups with fewer than 12 months are reported as "too few months" without an
interval. No p-value is read as a decision and no correction is applied: the table describes where a
champion's advantage or disadvantage sits.

## Synthetic stress tests: deferred, with the reason

A synthetic stress test feeds a fitted model inputs it has not seen (shocked levels, broken
correlations, missing channels). The arena stores predictions, not fitted models, so every stress
test needs the champions refitted with their recorded settings, on every seed. That is Track T-scale
compute and engineering. It is deferred to after Track T and will get its own written rules before it
runs.

## Output

`python -m prometheus.selection.robustness` writes `docs/model_selection/results/regime_split.json`
and `docs/model_selection/REGIME_SPLIT.md`.
