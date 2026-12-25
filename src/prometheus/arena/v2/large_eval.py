"""Track L after its search (protocol section 9): champions, evaluation and hypotheses L1-L9.

Three stages, in this order, and the code keeps the order:

1. `champions`: C, D, H and K of each panel from the track L validation losses at 300 draws, and
   C at 3,000 draws, written to `manifests/champions_large.json` with the SHA-256 of every
   selection file it read. Nothing here reads a test sample.
2. `evaluate`: the setting each model would have chosen after 30, 100, 300, 1,000 and 3,000 draws
   (the others: 30 and 300) is trained with seeds 0-4 and scored once on the test months, through
   `study.evaluate` unchanged. A hybrid at 300 draws is also scored with its classical-layer
   control. It refuses to run unless `champions_large.json` is committed and unchanged in git and
   every selection file still has the digest recorded there. A point whose setting equals an
   earlier point's is not fitted again; the 30-draw point is track B's own evaluation when the
   replay found track B's setting (`prefix_matches_track_b`).
3. `report`: L1-L9 (Holm over the nine, the bootstrap and decision rule of section 6), the tuning
   curves (validation and test loss at each number of draws) and the change from track B.

The basic rules and the econometric models take no draws, so their track L result is their track
B result (protocol section 9). The search code (`study`, `large`) is imported, not changed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
import traceback
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from prometheus.arena.v2 import large, study

CHAMPIONS_L = large.MANIFESTS / "champions_large.json"
RESULTS_L = study.OUTPUT / "results" / "large_results.json"
CURVE_DEEP = (30, 300)
CONTROL = "classical"
NICE = 10
MAX_WORKERS = 12
SEEDS = len(study.SEEDS)

HYPOTHESES = (
    ("L1", "n1_inflation", "D300", "C300", "the best deep model is not better (300 draws each)"),
    ("L2", "n2_volatility", "D300", "C300", "the best deep model is not better (300 draws each)"),
    ("L3", "n3_return", "D300", "C300", "the best deep model is not better (300 draws each)"),
    ("L4", "n1_inflation", "D300", "C3000", "not better (deep at 300, classical at 3,000 draws)"),
    ("L5", "n2_volatility", "D300", "C3000", "not better (deep at 300, classical at 3,000 draws)"),
    ("L6", "n3_return", "D300", "C3000", "not better (deep at 300, classical at 3,000 draws)"),
    ("L7", "n1_inflation", "H300", "K300", "the circuit does not help (300 draws each)"),
    ("L8", "n2_volatility", "H300", "K300", "the circuit does not help (300 draws each)"),
    ("L9", "n3_return", "H300", "K300", "the circuit does not help (300 draws each)"),
)


class OrderError(RuntimeError):
    """A stage was asked for before the stage it depends on."""


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _family(name: str) -> str:
    from prometheus.arena.v2 import models

    return str(models.family(name))


def _plan(plan_path: Path) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = json.loads(plan_path.read_text("utf-8"))["jobs"]
    return jobs


def _point(selection: Mapping[str, Any], draws: int) -> dict[str, Any]:
    for point in selection["curve"]:
        if point["draws"] == draws:
            return dict(point)
    raise OrderError(f"{selection['problem']}/{selection['model']}: no {draws}-draw point")


def _lowest(table: Mapping[str, float], families: Mapping[str, str], kinds: Sequence[str]) -> str:
    names = [n for n in table if families[n] in kinds]
    if not names:
        raise OrderError(f"no model of {kinds}")
    return min(names, key=table.__getitem__)


# --- 1. champions -------------------------------------------------------------------------------


def champions(
    *,
    plan_path: Path = large.PLAN,
    track_b: Path = study.CHAMPIONS,
    directories: Mapping[int, Path] | None = None,
    output: Path = CHAMPIONS_L,
) -> dict[str, Any]:
    """Name C300, D300, H300, K300 and C3000 of each panel from validation losses alone."""
    dirs = directories or {s: large.directory_of(s) for s in (0, 1, 2, 3)}
    jobs = _plan(plan_path)
    missing = [
        f"{j['problem']}/{j['model']} ({j['trials']})"
        for j in jobs
        if not (dirs[j["stage"]] / f"{j['problem']}__{j['model']}.json").is_file()
    ]
    if missing:
        raise OrderError(
            f"the track L search is not finished: {len(missing)} missing, {missing[:3]}"
        )
    reference = json.loads(track_b.read_text("utf-8"))
    out: dict[str, Any] = {
        "rule": "protocol section 6 on track L validation losses: C among basic rules, "
        "econometric and classical machine-learning models; D deep; H hybrid; K H's control",
        "written_before_any_track_l_test_prediction": True,
        "written": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "selection_sha256": {},
        "panels": {},
    }
    for panel in dict.fromkeys(j["problem"] for j in jobs):
        fixed = {
            n: float(v)
            for n, v in reference[panel]["validation_losses"].items()
            if _family(n) in ("basic", "econometric")
        }
        at300, at3000 = dict(fixed), dict(fixed)
        families = {n: _family(n) for n in fixed}
        for job in (j for j in jobs if j["problem"] == panel):
            path = dirs[job["stage"]] / f"{panel}__{job['model']}.json"
            out["selection_sha256"][str(path.relative_to(path.parents[2]))] = _digest(path)
            selection = json.loads(path.read_text("utf-8"))
            families[job["model"]] = _family(job["model"])
            if job["trials"] == large.TRIALS_CHEAP:
                at3000[job["model"]] = float(
                    _point(selection, large.TRIALS_CHEAP)["validation_loss"]
                )
            else:
                at300[job["model"]] = float(_point(selection, large.TRIALS_L)["validation_loss"])
        hybrid = _lowest(at300, families, ("hybrid",))
        out["panels"][panel] = {
            "C300": _lowest(at300, families, ("basic", "econometric", "ml")),
            "D300": _lowest(at300, families, ("deep",)),
            "H300": hybrid,
            "K300": f"{hybrid}:{CONTROL}",
            "C3000": _lowest(at3000, families, ("basic", "econometric", "ml")),
            "validation_losses_300": at300,
            "validation_losses_3000": at3000,
        }
    if output.is_file():
        old = json.loads(output.read_text("utf-8"))
        if {k: old.get(k) for k in ("panels", "selection_sha256")} != {
            k: out[k] for k in ("panels", "selection_sha256")
        }:
            raise OrderError(f"{output.name} exists and differs; champions are written once")
        return dict(old)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return out


# --- 2. evaluation ------------------------------------------------------------------------------


def committed(path: Path) -> bool:
    """The file is tracked by git and has no change against HEAD."""
    run = [  # noqa: S607 - git from PATH, as every tool in this repository
        ["git", "ls-files", "--error-unmatch", str(path)],
        ["git", "diff", "--quiet", "HEAD", "--", str(path)],
    ]
    return all(
        subprocess.run(c, cwd=path.parent, capture_output=True, check=False).returncode == 0  # noqa: S603
        for c in run
    )


def check_order(champions_path: Path = CHAMPIONS_L, base: Path | None = None) -> dict[str, Any]:
    """The champions file, if test predictions may be made now; otherwise `OrderError`."""
    if not champions_path.is_file():
        raise OrderError("no champions_large.json: run `champions` first")
    if not committed(champions_path):
        raise OrderError("champions_large.json is not committed: commit it before any test run")
    recorded: dict[str, Any] = json.loads(champions_path.read_text("utf-8"))
    root = base or champions_path.parents[1]
    for name, digest in recorded["selection_sha256"].items():
        if _digest(root / name) != digest:
            raise OrderError(f"{name} changed after the champions were named")
    return recorded


def jobs(
    plan_path: Path = large.PLAN, directories: Mapping[int, Path] | None = None
) -> list[dict[str, Any]]:
    """One job a model and number of draws, with the setting it would have chosen."""
    dirs = directories or {s: large.directory_of(s) for s in (0, 1, 2, 3)}
    out: list[dict[str, Any]] = []
    longest: dict[tuple[str, str], dict[str, Any]] = {}
    for job in _plan(plan_path):  # the 3,000-draw file holds every point of the 300-draw one
        key = (job["problem"], job["model"])
        if key not in longest or job["trials"] > longest[key]["trials"]:
            longest[key] = job
    for (panel, model), job in longest.items():
        selection = json.loads((dirs[job["stage"]] / f"{panel}__{model}.json").read_text("utf-8"))
        family = _family(model)
        draws = large.CURVE if family in ("ml", "compressed") else CURVE_DEEP
        seen: dict[str, tuple[int | str, list[str]]] = {}
        for n in (d for d in draws if d <= job["trials"]):
            point = _point(selection, n)
            params = json.dumps(point["params"], sort_keys=True)
            entry: dict[str, Any] = {
                "problem": panel,
                "model": model,
                "family": family,
                "draws": n,
                "params": point["params"],
                "validation_loss": point["validation_loss"],
                "seconds_per_fit": float(selection["trial_seconds"][point["trial"]] or 0.0),
                "ablations": ["trainable", CONTROL]
                if family == "hybrid" and n == large.TRIALS_L
                else ["trainable"],
            }
            source, held = seen.get(params, (n, []))
            if n == study.TRIALS_B and selection.get("prefix_matches_track_b"):
                # track B evaluated every ablation of a hybrid
                source, held = "track_b", ["trainable", CONTROL]
            if source != n and set(entry["ablations"]) <= set(held):
                entry["same_as"] = source
            else:
                source, held = n, entry["ablations"]
            seen[params] = (source, held)
            out.append(entry)
    return out


def fits(job: Mapping[str, Any]) -> int:
    if "same_as" in job:
        return 0
    seeds = SEEDS if study._stochastic(job["model"]) else 1
    return seeds * len(job["ablations"])


def estimate(planned: Sequence[Mapping[str, Any]], workers: int) -> dict[str, Any]:
    """Hours from the recorded seconds of the very trials to refit (measured with 14 searches at
    once, so an estimate, not a measurement)."""
    seconds = sum(fits(j) * j["seconds_per_fit"] for j in planned)
    by_family: dict[str, float] = {}
    for j in planned:
        by_family[j["family"]] = by_family.get(j["family"], 0.0) + fits(j) * j["seconds_per_fit"]
    longest = max((fits(j) * j["seconds_per_fit"] for j in planned), default=0.0)
    return {
        "jobs": len(planned),
        "fits": sum(fits(j) for j in planned),
        "processor_hours": round(seconds / 3600, 1),
        "wall_hours_lower_bound": round(max(seconds / workers, longest) / 3600, 1),
        "longest_job_hours": round(longest / 3600, 1),
        "processor_hours_by_family": {k: round(v / 3600, 1) for k, v in sorted(by_family.items())},
    }


def directory(draws: int, work: Path = large.WORK_L) -> Path:
    return work / f"draws_{draws}"


def run_job(job: Mapping[str, Any], work: Path = large.WORK_L) -> str:
    """One evaluation in a worker, through `study.evaluate`; returns the error, if any."""
    import torch

    torch.set_num_threads(1)
    folder = directory(int(job["draws"]), work)
    selection = folder / "selection" / f"{job['problem']}__{job['model']}.json"
    selection.parent.mkdir(parents=True, exist_ok=True)
    selection.write_text(
        json.dumps({"B": {"params": job["params"], "max_epochs": large.EPOCHS_L}}), "utf-8"
    )
    try:
        study.evaluate(
            job["problem"],
            job["model"],
            work=folder,
            selection_dir=selection.parent,
            tracks=["B"],
            ablation_set=job["ablations"],
        )
    except Exception:  # a failed job is reported and the others go on
        return traceback.format_exc(limit=8)
    return ""


def done(job: Mapping[str, Any], work: Path = large.WORK_L) -> bool:
    folder = directory(int(job["draws"]), work) / "evaluation"
    return (folder / f"{job['problem']}__{job['model']}.npz").is_file()


def _worker() -> None:  # pragma: no cover - runs in the spawned workers
    os.nice(NICE)


def evaluate(
    planned: Sequence[Mapping[str, Any]], *, workers: int, work: Path = large.WORK_L
) -> int:
    if workers < 1 or workers > MAX_WORKERS:
        raise ValueError(f"workers must be 1..{MAX_WORKERS}")
    check_order()
    for variable in large._THREADS:
        os.environ[variable] = "1"
    todo = sorted(
        (j for j in planned if fits(j) and not done(j, work)),
        key=lambda j: -fits(j) * j["seconds_per_fit"],  # the longest first, as the search did
    )
    print(f"{len(todo)} evaluations, {workers} workers, nice {NICE}", flush=True)
    failures = 0
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=_worker) as pool:
        futures = {pool.submit(run_job, j, work): j for j in todo}
        for count, future in enumerate(as_completed(futures), start=1):
            error = future.result()
            failures += bool(error)
            j = futures[future]
            verdict = "FAILED" if error else "done"
            print(f"[{count}/{len(todo)}] {j['problem']} {j['model']} {j['draws']} {verdict}")
            if error:
                print(error, flush=True)
    return 1 if failures else 0


# --- 3. report ----------------------------------------------------------------------------------


def predictions(
    job: Mapping[str, Any], label: str, work: Path = large.WORK_L, track_b: Path = study.WORK
) -> dict[str, np.ndarray]:
    """{"test": (seeds, samples), "validation": ...} of a job's model or `model:ablation`."""
    source = job.get("same_as")
    if source == "track_b":
        folder = track_b / "evaluation"
    else:
        folder = directory(int(source if source is not None else job["draws"]), work) / "evaluation"
    with np.load(folder / f"{job['problem']}__{job['model']}.npz") as arrays:
        out = {}
        for part in ("test", "validation"):
            keys = sorted(
                (k for k in arrays.files if k.startswith(f"{part}|{label}|B|")),
                key=lambda k: int(k.rsplit("|", 1)[1]),
            )
            if not keys:
                raise OrderError(f"{job['problem']}/{label} at {job.get('draws')}: no predictions")
            out[part] = np.stack([arrays[k] for k in keys])
    return out


def _panel(
    panel: str,
    chosen: Mapping[str, str],
    mine: Sequence[Mapping[str, Any]],
    work: Path,
    track_b: Path,
) -> tuple[dict[str, np.ndarray], dict[str, list[dict[str, Any]]]]:
    """(monthly test loss of each role, the tuning curve of each model) of one panel."""
    from prometheus.arena.v2 import measures, problems

    problem = problems.build(panel)
    data = problems.scaled(problem)

    def loss(forecasts: np.ndarray, rows: np.ndarray) -> np.ndarray:
        per_seed = [
            measures.monthly(problem, rows, measures.losses(problem, data, rows, f))[1]
            for f in forecasts
        ]
        result: np.ndarray = np.mean(per_seed, axis=0)
        return result

    def at(model: str, draws: int, label: str | None = None) -> dict[str, np.ndarray]:
        job: Mapping[str, Any]
        if _family(model) in ("basic", "econometric"):
            job = {"problem": panel, "model": model, "draws": 0, "same_as": "track_b"}
        else:
            job = next(j for j in mine if j["model"] == model and j["draws"] == draws)
        return predictions(job, label or model, work, track_b)

    roles = {
        "C300": at(chosen["C300"], large.TRIALS_L),
        "D300": at(chosen["D300"], large.TRIALS_L),
        "H300": at(chosen["H300"], large.TRIALS_L),
        "K300": at(chosen["H300"], large.TRIALS_L, chosen["K300"]),
        "C3000": at(chosen["C3000"], large.TRIALS_CHEAP),
    }
    monthly = {role: loss(f["test"], problem.test) for role, f in roles.items()}
    curves: dict[str, list[dict[str, Any]]] = {}
    for job in mine:
        forecast = predictions(job, job["model"], work, track_b)
        curves.setdefault(job["model"], []).append(
            {
                "draws": job["draws"],
                "validation_loss_search": job["validation_loss"],
                "validation_loss_refit": float(
                    loss(forecast["validation"], problem.validation).mean()
                ),
                "test_loss": float(loss(forecast["test"], problem.test).mean()),
                "test_loss_seed_spread": float(
                    np.std([loss(f[None], problem.test).mean() for f in forecast["test"]])
                ),
            }
        )
    return monthly, curves


def change_from_track_b(curves: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """Test loss at 30 draws (track B's setting) and at 300, and whether the change exceeds the
    larger of the two seed spreads."""
    change: dict[str, Any] = {}
    for model, points in curves.items():
        by = {p["draws"]: p for p in points}
        if 30 in by and 300 in by:
            spread = max(by[30]["test_loss_seed_spread"], by[300]["test_loss_seed_spread"])
            change[model] = {
                "test_loss_30": by[30]["test_loss"],
                "test_loss_300": by[300]["test_loss"],
                "exceeds_seed_spread": bool(
                    abs(by[300]["test_loss"] - by[30]["test_loss"]) > spread
                ),
            }
    return change


def report(
    planned: Sequence[Mapping[str, Any]],
    recorded: Mapping[str, Any],
    *,
    work: Path = large.WORK_L,
    track_b: Path = study.WORK,
) -> dict[str, Any]:
    from prometheus.arena.v2 import statistics

    out: dict[str, Any] = {"hypotheses": {}, "curves": {}, "change_from_track_b": {}}
    monthly: dict[tuple[str, str], np.ndarray] = {}
    for panel, chosen in recorded["panels"].items():
        mine = [j for j in planned if j["problem"] == panel]
        roles, curves = _panel(panel, chosen, mine, work, track_b)
        monthly |= {(panel, role): values for role, values in roles.items()}
        out["curves"][panel] = curves
        out["change_from_track_b"][panel] = change_from_track_b(curves)
    pairs = [(n, monthly[(p, a)], monthly[(p, b)]) for n, p, a, b, _ in HYPOTHESES]
    results = statistics.family_of_comparisons(pairs)
    for name, panel, a, b, expectation in HYPOTHESES:
        chosen = recorded["panels"][panel]
        results[name] |= {
            "problem": panel,
            "model": chosen[a],
            "against": chosen[b],
            "roles": f"{a} against {b}",
            "written_expectation": expectation,
            "test_months": len(monthly[(panel, a)]),
        }
    out["hypotheses"] = results
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m prometheus.arena.v2.large_eval")
    parser.add_argument("stage", choices=("champions", "estimate", "evaluate", "report"))
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    args = parser.parse_args(argv)
    try:
        if args.stage == "champions":
            made = champions()
            for panel, chosen in made["panels"].items():
                roles = ", ".join(f"{r} {chosen[r]}" for r in ("C300", "D300", "H300", "C3000"))
                print(f"{panel}: {roles}")
            print("written", CHAMPIONS_L, "- commit it before `evaluate`")
            return 0
        planned = jobs()
        if args.stage == "estimate":
            print(json.dumps(estimate(planned, args.workers), indent=1))
            return 0
        if args.stage == "evaluate":
            return evaluate(planned, workers=args.workers)
        made = report(planned, check_order())
        RESULTS_L.parent.mkdir(parents=True, exist_ok=True)
        RESULTS_L.write_text(json.dumps(made, indent=1, default=float) + "\n", encoding="utf-8")
        print("written", RESULTS_L)
        return 0
    except (OrderError, ValueError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
