# Model arena v2: test execution report

Research evidence only. Nothing here is a forecasting product or investment advice, and the repository's
research-only NO-GO status is unchanged.

This report records what was actually run, with the numbers read from the run's own log
(`pytest -q --cov=prometheus --cov-report=term-missing -p no:cacheprovider -rfE`, run on 2026-12-18). Where a
check has not been run yet, it says so.

## 1. What went wrong first: the continuous-integration build was red for nine commits

The second arena's code (`src/prometheus/arena/v2/`, about 3,400 statements) was committed from d82aa06 onward
with only a few tests. The repository's coverage gate (`fail_under = 94` in `pyproject.toml`, with a comment
that it must never be lowered to make a build pass) therefore failed. **Every CI run on `main` from d82aa06 to
c80f41e (nine commits) failed, and only on coverage**: the log read "total of 89 is less than fail-under=94",
and all 5,682 tests had passed (17 skipped). This was not noticed at the time because CI had not been checked
after each push. It was found on 2026-12-18.

The fix is tests, not a changed gate: no `omit` entry was added and the floor stayed at 94.

## 2. Result of the full suite after the fix (local)

| Quantity | Value |
|---|---|
| Tests passed | 5,803 |
| Skipped | 13 (the suite's own conditional skips; the earlier red CI runs had 17) |
| Errors | 1 (section 3) |
| Failed | 0 |
| Statements / missed | 39,586 / 2,209 |
| Total coverage | **94.42%** (gate: 94.0%, "Required test coverage of 94.0% reached") |
| Wall time | 5 h 18 min, because the machine was running the Track L search at load average about 30; CI runs the same suite in 14 to 28 minutes per Python version |

Before the new tests the last green CI run (commit 151938f) had 36,167 statements and 2,203 missed (93.91%,
rounded to 94). Adding the second arena's 3,416 statements at 99.27% coverage moved the total to 94.42%.

## 3. The one error, and what was done about it

`tests/unit/test_service_client.py::test_real_socket_typed_sdk_submission_worker_artifact_and_revocation` errored
**at fixture setup**, not in the assertions: the fixture starts a real service on a socket and polls it with a
0.5-second client timeout until it answers; on the loaded machine the service answered one probe with HTTP 503
"overloaded" (the service's own admission limit of 8 requests in flight), and the fixture treated only transport
errors as "not ready yet". The test is not part of the second arena and passed in the nine earlier CI runs.

It reproduced when run alone on the same loaded machine (18 passed, 1 error). The likely cause is that probes
which time out on the client side remain in flight on the server, so later probes are shed; this was not
separately proven. The fixture now treats a 503 during start-up as "not ready yet" and still fails on any other
service error or after the 10-second budget. The file then passed alone (19 passed, 17.97 s) at load average 20.
The full suite was not re-run locally after this change; CI ran it (section 9), and the test passed on all four Python versions.

## 4. Tests added for the second arena

118 tests in five new files plus two appended tests, on top of the 47 that existed (165 in total in
`tests/unit/test_arena_v2*.py`):

| File | Tests | What it exercises |
|---|---|---|
| `test_arena_v2.py` (existing) | 34 | the circuit against PennyLane and the parameter-shift rule, network gradients, a network memorising a handful of targets, no value from the test period in development, the loss counting a month once, training stopping early, a stopped search resuming to the same choice |
| `test_arena_v2_large.py` (existing) | 8 | the Track L plan and its stage order, the prefix property of longer searches, curve points, skipping what is already written |
| `test_arena_v2_summary.py` | 7 (2 new) | the web summary against the recorded results; the command, and `--write` into a temporary directory |
| `test_arena_v2_pipeline.py` | 29 | the whole study end to end on seven small synthetic problems: search, champions, evaluation, report, figures, documents, walk-forward and size extensions, Track L planning and a Track L job |
| `test_arena_v2_models.py` | 59 | every classical learner on regression and classification, the quantum-only models, the econometric models (including GARCH and HAR on synthetic daily returns), training branches and failure paths |
| `test_arena_v2_problems.py` | 16 | building each of the seven problems from fake series |
| `test_arena_v2_sources.py` | 8 | the data sources with a fake transport (no network) |
| `test_arena_v2_audit.py` | 4 | the audit of the first arena, on six representative model specifications |

Coverage of `prometheus.arena.v2`: 3,416 statements, 25 missed, **99.27%**. The remaining missed lines are
`__main__` 103, `audit_v1` 86-88 and 277, `documents` 748, `extensions` 60-61 and 287, `figures` 548,
`problems` 121 and 416, `study` 352, `summary` 153, and `verification` 53, 193, 246-254 and 347.

## 5. How the tests are kept from touching the recorded study

Several functions in the second arena bind their output directory as a default argument at definition time
(`study.search`, `study.evaluate`, `study.read_selection`, `report.build`, `statistics.compare`). A test that
forgot to pass a directory would have overwritten the recorded study. The pipeline tests therefore patch those
defaults and pass explicit temporary directories, and a guard fixture makes `study._write` raise if it is ever
pointed into `docs/arena_v2` or `arena_v2_work`. After the suite, `git status` shows no change to any
recorded result, to `docs/arena_v2/manifests/champions.json` or to the recorded selection files (the only
untracked result files are the two extension results written by their own runs).

## 6. What these tests do and do not show

They show that the code runs end to end, that its error paths behave, that known-answer control problems give
the known answers, and that the statistics and report code agree with hand calculations. They do **not** show
that any model forecasts well: the synthetic problems are small on purpose, and the forecasting results are in
[RESULTS_AND_LIMITATIONS.md](RESULTS_AND_LIMITATIONS.md). They run on CPU with classical simulation of the
circuits, so nothing here says anything about quantum hardware.

## 7. Static checks

On the working tree at the time of writing: `ruff check src tests tools` passed, and
`mypy --strict src tools/reproducible_build.py` reported no issues in 459 source files. Format checks were run
only on the explicit files CI lists and on the new test files, never directory-wide.

## 8. Not yet run

- The Track L evaluation, because the Track L search was still running (about 50 of 165 jobs done when this was
  written). Its test predictions have not been opened.

## 9. CI verdict after the push

Commit e29d565, CI run 50241897336 on `main`, 2026-12-18. **All four test legs passed.** The coverage gate, which
had failed on the nine commits before, was reached on each:

| Python | Result | Total coverage | Wall time |
|---|---|---|---|
| 3.11 | 5,800 passed, 17 skipped | 94.50% | 21 min 38 s |
| 3.12 | 5,800 passed, 17 skipped | 94.50% | 23 min 05 s |
| 3.13 | 5,800 passed, 17 skipped | 94.50% | 21 min 49 s |
| 3.14.7 | 5,800 passed, 17 skipped | 94.50% | 40 min 38 s |

CodeQL on the same commit also passed. The local run in section 2 (5,803 passed, 13 skipped, 1 error) differs from
CI by the skips that depend on the platform and by the service-client test of section 3, which passed in CI. The
other workflows (docker-build, frontend-ci, screen-reader) were not triggered by this commit, which changed only
tests and documents, so they were not re-checked here.
