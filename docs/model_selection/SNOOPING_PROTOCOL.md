# Data snooping and block length: protocol (2026-12-27)

Research evidence only. Written and committed **before** any number in it was computed. It checks how robust
conclusions already reported from the Track L test data are (assignments version 2, 3825f35). Those test data had
been read, so this is a **robustness check, not a new test**. Nothing here changes a champion, a status or an
assignment: the rules of [PROTOCOL.md](PROTOCOL.md) fix block 12 and the comparisons they name. The check was raised
by an external review of the repository (2026-12-27).

## 1. Questions

1. **Data snooping.** Each problem compared about fifty models with its basic rule. If many models are tried,
   one of them can look better than the basic rule by chance. After allowing for the whole search, is any model
   better than the basic rule? Holm's correction within a problem already controls the chance of a false "better"
   across those comparisons. Hansen's test of superior predictive ability (SPA) asks the same question as a single
   test, and it is more powerful when the models' errors are correlated, as they are here.
2. **Block length.** Every comparison uses a moving block of 12 months. Do the version 2 statuses, and the list of
   models significantly worse than the basic rule, change with blocks of 6 or 24 months?

## 2. Data

- Track L problems `n1_inflation`, `n2_volatility` and `n3_return`.
- Benchmark: the assignment's basic rule (`seasonal_naive`, `persistence`, `expanding_mean`).
- Models: every other model in the problem's `validation_losses_300` (`docs/arena_v2/manifests/champions_large.json`):
  51, 53 and 50 models. This includes the other basic rules.
- Monthly test losses as in assignments version 2 (`assign_v2.monthly_loader`: mean over seeds 0 to 4, mean over
  the samples of each month). Nothing is refitted.

## 3. SPA test

For model k and month t, the loss difference is d_kt = L_basic,t − L_k,t. A positive d means model k was more
accurate. The statistic is T = max(0, max_k √n · mean(d_k) / ω_k), with ω_k² estimated as n times the bootstrap
variance of mean(d_k). Models whose ω_k is zero are left out.

- Bootstrap: Politis and Romano's stationary bootstrap. The mean block length is 12 months (primary), with 6 and
  24 for sensitivity. 20,000 resamples, seed 0.
- Three p-values (Hansen 2005), from three ways of recentring the bootstrap:
  - lower: max(mean, 0);
  - consistent (SPA_c, the one read): the mean if √n · mean / ω ≥ −√(2 log log n), otherwise 0;
  - upper: the mean, which is White's reality check with studentised differences.
- Reading: SPA_c p below 0.05 at mean block 12 means at least one model is better than the basic rule after the
  whole search is allowed for. Holm's correction over the three problems is reported beside it. The model with the
  largest studentised mean difference is named.

**Expectations, written now.** N2: SPA_c p below 0.05, because the LSTM's margin over persistence is large.
N1: above 0.05. The SARIMA's raw p was 0.025 for one comparison, and allowing for fifty raises it. N3: close
to 1, because no model beat the historical mean on average.

## 4. Block-length sensitivity

For blocks of 6, 12 and 24 months (moving-block bootstrap, 20,000 resamples, seed 0, `arena.v2.statistics.compare`):

- the champion against the basic rule on each N problem, with Holm's correction over the same seven-problem
  family as version 2. The four exploratory problems keep their recorded p-values: they come from track B and are
  not recomputed. The decision and the status follow PROTOCOL.md section 5;
- every model against the basic rule, Holm within the problem. The models decided "worse" (the `rejected` list)
  are counted and named per block.

Block 12 must reproduce the recorded version 2 p-values. The computation checks this and stops on a mismatch.

## 5. What the results can change

Nothing in the assignments. A status that flips under another block length is reported as a sensitivity in the
thesis. So is an SPA result that disagrees with the Holm-based reading.

## 6. Output

`python -m prometheus.selection.snooping` writes `docs/model_selection/results/snooping.json` and
`docs/model_selection/SNOOPING.md`. It runs on one core and takes minutes.
