# Fault tolerance: what protects the experiments

Research evidence only; the repository's research-only NO-GO status is unchanged.

The Track L search was running when this was written (started 2026-12-17, 14 worker processes). Rule followed
throughout: **its code was not edited and its processes were not signalled.** That rule is why several items
the request asks for are listed below as not done.

## What already existed (second arena)

| Mechanism | Where | What it does |
|---|---|---|
| Per-trial journal | `arena/v2/study.py`, `Journal` | every finished trial is appended as one JSON line as soon as it ends; the first line is a stamp (data hash, library versions, seed, epoch limit, patience) |
| Resume without refitting | `Journal.recall` | the sampler is seeded and sees only earlier losses, so a restarted search draws the same settings and takes the recorded result instead of refitting; a record is used only if its settings match, and the whole file only if the stamp matches |
| A line cut short by a stop | `Journal.__init__` | ignored; the trial is run again |
| Atomic writes | `study._write`, `Journal._rewrite` | write to a temporary file, then replace |
| Skip finished jobs | `large.pending` | a job whose selection file exists is not run again |
| Failure isolation | `large.main`, `study.search` | one job's exception is recorded with its traceback and the pool goes on; a trial that raises is recorded as failed |
| Controlled parallelism | `--workers`, thread variables | each worker is limited to one thread for OpenMP, MKL and OpenBLAS |

Observed: 0 failed jobs in 339 searches and 362 evaluations of the main study, and 0 in the 54 Track L jobs
finished by 2026-12-19.

## What was added now (`prometheus.selection`)

| Mechanism | Where | Tested by |
|---|---|---|
| SQLite index of every trial and evaluation run, WAL mode, `synchronous=FULL`, one transaction per source file, natural unique keys | `registry.py` | importing twice changes nothing; a changed file replaces its rows |
| No partial rows on a failed import | `registry.import_evaluation` | a malformed file leaves the earlier rows and no source entry |
| Rollback on error | `registry.transaction` | an injected exception inside a transaction leaves nothing |
| Reconcile with the plan | `registry.reconcile` | complete, incomplete, missing and unplanned searches are named |
| Consistent, checked backups | `registry.backup`, `verify_backup` | SQLite backup API, `integrity_check`, SHA-256 recorded; a flipped byte is detected |
| Stale-job detection | `monitor.job_state` | a journal not written for 6 hours while its job is unfinished is reported `stale` |
| Resource readings | `monitor.resources` | free disk, free memory, load average, highest thermal-zone temperature |
| Backup of the unversioned evidence | `ECONS_backups/arena_v2_work-20261219T0110/` | 1,080 files with a `SHA256SUMS` list; `sha256sum -c SHA256SUMS` re-checks it |

## Not done, and why

| Requested | Status | Reason |
|---|---|---|
| Epoch-level checkpoints (weights, optimiser, scheduler, random states) | **not done** | trials last seconds to minutes, so the trial is the unit of recovery; adding mid-trial checkpoints means editing `training.py`, which the running search imports |
| Heartbeat or lease per worker | **not done**; replaced by the journal-age check | needs a change in the running worker code |
| Automatic suspension at resource thresholds | **not done** | it would mean signalling the running search; the monitor reports the readings and leaves the decision to a person |
| GPU memory management | **not applicable** | the machine has no GPU in use (torch CPU build) |
| Retry policies with recorded configuration changes | **partial** | failed trials are recorded, not retried; no configuration is ever changed on retry because there are no retries |
| Git commit per trial | **not recorded** | the journals predate this request; the commit is known per job from the repository history |

## Recovery procedures

- **Search stopped (crash, reboot, power):** run the same command again; finished jobs are skipped and each
  unfinished search continues from its journal.
- **Journal with a damaged last line:** nothing to do; the line is ignored and the trial re-run.
- **Registry damaged or lost:** delete `arena_v2_work/registry.sqlite3` and run
  `python -m prometheus.selection registry`; it is an index rebuilt from the journals and evaluation files.
  To use a backup instead, check it with `registry.verify_backup(path, sha256)` against the `backups` table.
- **Journals or evaluation files damaged:** compare with the checksummed copy in `ECONS_backups/` and restore the
  damaged files from it; for files written after the backup, the last backup is the limit of what can be restored.
