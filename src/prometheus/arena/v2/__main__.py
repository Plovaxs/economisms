"""`python -m prometheus.arena.v2 {search,champions,evaluate,report}`.

Jobs run in separate processes of one thread each. A job whose output is already on disk is skipped,
so a stopped run continues where it was.
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import sys
import time
import traceback
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed

_THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def _problems(names: Sequence[str]) -> list[str]:
    from prometheus.arena.v2 import problems

    every = {"all": [*problems.PANELS, *problems.EXPLORATORY], "panels": list(problems.PANELS)}
    out: list[str] = []
    for name in names:
        out += every.get(name, [name])
    return out


def _jobs(stage: str, names: list[str], wanted: list[str] | None) -> list[tuple[str, str]]:
    from prometheus.arena.v2 import econometric, models, problems, study

    jobs: list[tuple[str, str]] = []
    for problem_name in names:
        problem = problems.development(problems.build(problem_name))
        every = [*econometric.models_for(problem), *models.searched_models(problem)]
        if stage == "evaluate":
            every = [*problem.basic, *every]
        for model in every:
            if wanted and model not in wanted:
                continue
            done = (
                study.selection_path(problem_name, model)
                if stage == "search"
                else study.WORK / "evaluation" / f"{problem_name}__{model}.json"
            )
            if not done.is_file():
                jobs.append((problem_name, model))
    return jobs


def _run(stage: str, problem: str, model: str, trials: int, epochs: int) -> tuple[float, str]:
    import torch

    from prometheus.arena.v2 import study

    torch.set_num_threads(1)
    start = time.perf_counter()
    try:
        if stage == "search":
            study.search(problem, model, trials=trials, max_epochs=epochs)
        else:
            study.evaluate(problem, model)
    except Exception:  # a failed job is reported and the rest go on
        return time.perf_counter() - start, traceback.format_exc(limit=8)
    return time.perf_counter() - start, ""


def main(argv: Sequence[str] | None = None) -> int:
    from prometheus.arena.v2 import study

    parser = argparse.ArgumentParser(prog="python -m prometheus.arena.v2")
    parser.add_argument("stage", choices=("search", "champions", "evaluate", "report"))
    parser.add_argument("--problems", nargs="+", default=["all"])
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--trials", type=int, default=study.TRIALS_B)
    parser.add_argument("--epochs", type=int, default=study.EPOCHS_B)
    arguments = parser.parse_args(argv)
    for variable in _THREADS:
        os.environ[variable] = "1"
    names = _problems(arguments.problems)
    if arguments.stage == "report":
        from prometheus.arena.v2 import report

        report.build()
        print("written", study.OUTPUT / "results")
        return 0
    if arguments.stage == "champions":
        for problem, chosen in study.champions(names).items():
            print(problem, {k: v for k, v in chosen.items() if k != "validation_losses"})
        return 0
    jobs = _jobs(arguments.stage, names, arguments.models)
    print(f"{len(jobs)} jobs, {arguments.workers} workers", flush=True)
    failures = 0
    context = multiprocessing.get_context("spawn")
    # one job a process when costs are measured, so that the peak memory is that job's own
    each = 1 if arguments.stage == "evaluate" else None
    with ProcessPoolExecutor(
        arguments.workers, mp_context=context, max_tasks_per_child=each
    ) as pool:
        futures = {
            pool.submit(_run, arguments.stage, p, m, arguments.trials, arguments.epochs): (p, m)
            for p, m in jobs
        }
        for count, future in enumerate(as_completed(futures), start=1):
            problem, model = futures[future]
            seconds, error = future.result()
            failures += bool(error)
            status = "FAILED" if error else "done"
            print(f"[{count}/{len(jobs)}] {problem} {model} {status} {seconds:.0f}s", flush=True)
            if error:
                print(error, flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
