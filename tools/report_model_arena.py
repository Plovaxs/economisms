"""Write `docs/arena/VALIDATION.md` from the files the validation stages produced.

    python tools/report_model_arena.py

No number in the report is typed by hand: all come from `docs/arena/results.json` and
`docs/arena/validation/`, written by `tools/validate_model_arena.py`.
"""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
from typing import Any

ARENA = Path(__file__).resolve().parents[1] / "docs" / "arena"
TASKS = ("recession", "inflation", "volatility", "market_return")
TITLES = {
    "recession": "Recession, 6 months ahead",
    "inflation": "Inflation, next month",
    "volatility": "S&P 500 volatility, next month",
    "market_return": "Market excess return, next month",
}
ADVANCED = ("deep", "quantum", "hybrid")
CONTROL_NAMES = {
    "small_net": "a small network on the same 4 inputs",
    "rbf_compressed": "an RBF kernel on the same 4 inputs",
    "twin_mlp": "its classical twin",
    "twin_gru": "its classical twin",
}
SHORT = {"better": "**B**", "worse": "W", "no detectable difference": "·"}
VERDICTS = ("better", "worse", "no detectable difference")


def load(name: str) -> Any:
    return json.loads((ARENA / name).read_text(encoding="utf-8"))


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
        *("| " + " | ".join(row) + " |" for row in rows),
        "",
    ]


def load_all() -> dict[str, Any]:
    """Every file the report and the figures are drawn from."""
    return {
        "record": load("results.json"),
        "data": load("validation/data.json"),
        "reproduce": load("validation/reproduce.json"),
        "statistics": load("validation/statistics.json"),
        "seeds": load("validation/seeds.json"),
        "controls": load("validation/controls.json"),
        "expanding": {t: load(f"validation/expanding_{t}.json") for t in TASKS},
    }


def plain(verdict: str) -> str:
    """One vocabulary for every verdict. The quantum comparisons phrase theirs differently, and
    a phrase this does not know is an error rather than a silent "no difference"."""
    return {
        "better": "better",
        "worse": "worse",
        "no detectable difference": "no detectable difference",
        "the quantum part helps": "better",
        "the quantum part hurts": "worse",
    }[verdict]


def analyses(task: str, key: str, files: dict[str, Any]) -> dict[str, str]:
    """One model's verdict against the classical reference under every analysis."""
    against = files["statistics"]["tasks"][task]["against_reference"][key]
    holm = against["dm_p_value_holm"]
    dm = "no detectable difference"
    if holm < 0.05:
        dm = "better" if against["difference"] < 0 else "worse"
    return {
        "recorded run": files["record"]["tasks"][task]["models"][key]["verdict"],
        "block 3": against["verdict_by_block"]["3"],
        "block 6": against["verdict_by_block"]["6"],
        "block 12": against["verdict_by_block"]["12"],
        "block 24": against["verdict_by_block"]["24"],
        "Diebold-Mariano": dm,
        "10 seeds": files["seeds"]["tasks"][task]["models"][key]["verdict"],
        "yearly refit": files["expanding"][task]["against_reference"][key]["verdict_by_block"][
            "12"
        ],
    }


def verdict_matrix(files: dict[str, Any]) -> dict[str, dict[str, dict[str, str]]]:
    """task -> model -> analysis -> verdict."""
    return {
        task: {
            key: analyses(task, key, files)
            for key in files["statistics"]["tasks"][task]["against_reference"]
        }
        for task in TASKS
    }


def headline_picks(record: dict[str, Any]) -> list[tuple[str, str]]:
    """The 12 comparisons of the recorded answer: best of each family, chosen on validation."""
    return [(task, record["tasks"][task]["family_best"][f]) for task in TASKS for f in ADVANCED]


def exceptions(files: dict[str, Any]) -> list[dict[str, Any]]:
    """Every analysis in which an advanced model came out better, with what it takes to read it."""
    models = files["record"]["tasks"]["recession"]["models"]
    found = []
    for task, by_model in verdict_matrix(files).items():
        for key, by_analysis in by_model.items():
            if models[key]["family"] not in ADVANCED:
                continue
            for analysis, verdict in by_analysis.items():
                if verdict != "better":
                    continue
                item = {"task": task, "model": key, "analysis": analysis}
                if analysis == "yearly refit":
                    refit = files["expanding"][task]
                    reference, strongest = refit["reference_model"], refit["strongest_classical"]
                    once = files["statistics"]["tasks"][task]["metrics"]
                    against = refit["against_reference"][key]
                    item.update(
                        reference=reference,
                        reference_skill_once=once[reference]["skill_percent"],
                        reference_skill_refit=refit["skill_percent"][reference],
                        skill_refit=refit["skill_percent"][key],
                        difference=against["difference_percent_of_reference_loss"],
                        verdict_block_24=against["verdict_by_block"]["24"],
                        dm_p=against["dm_p_value"],
                        dm_holm=against["dm_p_value_holm"],
                        strongest=strongest,
                        strongest_skill=refit["skill_percent"][strongest],
                        strongest_verdict=refit["against_strongest_classical"][key][
                            "verdict_by_block"
                        ]["12"],
                        strongest_difference=refit["against_strongest_classical"][key][
                            "difference_percent_of_reference_loss"
                        ],
                    )
                found.append(item)
    return found


def exception_text(item: dict[str, Any], labels: dict[str, str]) -> str:
    head = f"{labels[item['model']]} on {TITLES[item['task']]}, {item['analysis']}"
    if item["analysis"] != "yearly refit":
        return f"- **{head}**: better than the classical reference."
    return (
        f"- **{head}**: {item['difference']:+.1f}% error against "
        f"{labels[item['reference']]}. Read it with care: {labels[item['reference']]} itself "
        f"fell from {item['reference_skill_once']:+.1f}% to "
        f"{item['reference_skill_refit']:+.1f}% skill when refitted every year. Against "
        f"{labels[item['strongest']]} ({item['strongest_skill']:+.1f}% skill), the strongest "
        f"classical model of that analysis, the difference is {item['strongest_difference']:+.1f}% "
        f"and the verdict is **{item['strongest_verdict']}**. With 24-month blocks against "
        f"{labels[item['reference']]}: {item['verdict_block_24']}; Diebold-Mariano p = "
        f"{item['dm_p']:.3f}, {item['dm_holm']:.2f} after Holm's adjustment."
    )


def recession_months() -> tuple[int, int]:
    with gzip.open(ARENA / "validation" / "predictions.csv.gz", "rt", newline="") as handle:
        months = {
            r["target_month"]: float(r["target"])
            for r in csv.DictReader(handle)
            if r["task"] == "recession" and r["part"] == "test"
        }
    return int(sum(months.values())), len(months)


def render(files: dict[str, Any]) -> str:
    """The whole report as text, from the files `load_all` reads."""
    record, data, repro = files["record"], files["data"], files["reproduce"]
    stats, seeds = files["statistics"], files["seeds"]
    controls, expanding = files["controls"], files["expanding"]

    models = record["tasks"]["recession"]["models"]
    labels = {k: v["label"] for k, v in models.items()}
    family = {k: v["family"] for k, v in models.items()}
    model_keys = [k for k, v in models.items() if v["role"] == "competitor"]

    matrix = verdict_matrix(files)
    analysis_names = list(next(iter(matrix["recession"].values())))
    cells = [
        (task, key, name, verdict)
        for task, by_model in matrix.items()
        for key, by_analysis in by_model.items()
        for name, verdict in by_analysis.items()
    ]
    advanced = [c for c in cells if family[c[1]] in ADVANCED]
    n_models = sum(family[k] in ADVANCED for k in model_keys)
    better = [c for c in advanced if c[3] == "better"]
    pairs = [
        (task, key, v)
        for task, by_model in matrix.items()
        for key, v in by_model.items()
        if family[key] in ADVANCED
    ]
    robust_worse = [(t, k) for t, k, v in pairs if all(x == "worse" for x in v.values())]
    borderline = [
        (t, k) for t, k, v in pairs if v["recorded run"] == "worse" and (t, k) not in robust_worse
    ]
    elsewhere = [
        (t, k, [a for a, x in v.items() if x == "worse"])
        for t, k, v in pairs
        if v["recorded run"] != "worse" and "worse" in v.values()
    ]

    cross = [
        (t, k, v) for t, r in repro["tasks"].items() for k, v in r["cross_implementation"].items()
    ]
    leakage = [ok for r in repro["tasks"].values() for ok in r["leakage"].values()]
    placebo = controls["placebo"]
    status = [c["status"] for c in data["checks"]]
    target_gap = max(
        max(r["target_gap_against_raw_files"], r["naive_gap_against_raw_files"])
        for r in repro["tasks"].values()
    )
    loss_gap = max(r["largest_relative_loss_gap_against_record"] for r in repro["tasks"].values())

    def name(task: str, key: str) -> str:
        return f"{labels[key]} ({TITLES[task]})"

    out: list[str] = [
        "# Model arena: validation report",
        "",
        "**Status.** Every check below was added **after** the first result had been seen. It "
        "verifies and stress-tests that result; it does not replace the pre-registered rule "
        "([protocol](../MODEL_ARENA_PROTOCOL.md)), and it is not an independent human review.",
        "",
        "## 1. Verdict",
        "",
    ]
    if better:
        recorded = sum(a == "recorded run" for _, _, a, _ in better)
        out += [
            f"**In the recorded, pre-registered run {recorded or 'no'} deep-learning, quantum or "
            "hybrid model was better than the best classical model. Over "
            f"{len(analysis_names)} analyses, {len(better)} of {len(advanced)} model-by-analysis "
            f"cells ({n_models} advanced models, {len(TASKS)} problems) came out better:**",
            "",
            *(exception_text(item, labels) for item in exceptions(files)),
        ]
    else:
        out.append(
            "**No deep-learning, quantum or hybrid model was better than the best classical "
            f"model** in any of {len(advanced)} model-by-analysis cells ({n_models} advanced "
            f"models, {len(TASKS)} problems, {len(analysis_names)} analyses)."
        )
    out += [
        "",
        "Best model of each family (picked on validation data, before the test period was "
        "scored), with its skill against the naive rule on the test months and its recorded "
        "verdict against the classical one (**B** better, W worse, · no detectable difference):",
        "",
    ]
    rows = []
    for task in TASKS:
        picks = record["tasks"][task]["family_best"]
        row = [TITLES[task]]
        for f in ("classical", *ADVANCED):
            key = picks[f]
            skill = stats["tasks"][task]["metrics"][key]["skill_percent"]
            mark = "" if f == "classical" else " " + SHORT[matrix[task][key]["recorded run"]]
            row.append(f"{labels[key]} {skill:+.1f}%{mark}")
        rows.append(row)
    out += table(["Problem", "Classical", "Deep", "Quantum", "Hybrid"], rows)

    picks12 = headline_picks(record)
    out += [
        f"The same {len(picks12)} comparisons under every analysis:",
        "",
    ]
    out += table(
        ["Analysis", "Better", "Worse", "No detectable difference"],
        [
            [a, *(str(sum(matrix[t][k][a] == v for t, k in picks12)) for v in VERDICTS)]
            for a in analysis_names
        ],
    )
    out += [
        "The 10-seed run picks its own family bests on validation data; its own answer reads: "
        f'"{seeds["answer"]}"',
        "",
        "Over all deep, quantum and hybrid models:",
        "",
        "- **Worse under every analysis:** "
        + ("; ".join(name(t, k) for t, k in robust_worse) or "none")
        + ".",
        "- **Recorded as worse, but not under every analysis:** "
        + ("; ".join(name(t, k) for t, k in borderline) or "none")
        + ".",
        "- **Not recorded as worse, but worse under at least one analysis:** "
        + ("; ".join(f"{name(t, k)} under {', '.join(a)}" for t, k, a in elsewhere) or "none")
        + ".",
        "",
    ]
    out += table(
        ["Check", "Result"],
        [
            [
                "Data match the publishers",
                f"{status.count('pass')} pass, {status.count('note')} note, "
                f"{status.count('FAIL')} fail (section 2)",
            ],
            ["Targets and naive forecasts rebuilt from raw files", f"largest gap {target_gap:.1e}"],
            [
                "Recorded losses recomputed from saved predictions",
                f"largest relative gap {loss_gap:.1e}",
            ],
            [
                "Models rebuilt outside the arena's code",
                f"{len(cross)} model-problem pairs, largest prediction gap "
                f"{max(v['largest_gap'] for _, _, v in cross):.1e}",
            ],
            ["Leakage tests", f"{sum(leakage)} of {len(leakage)} pass"],
            [
                "Placebo (pure noise)",
                f'{placebo["false_better"]} false "better" in {placebo["comparisons"]} comparisons',
            ],
        ],
    )

    out += ["## 2. The data are what their publishers say", ""]
    out += table(
        ["Check", "Status", "Detail"],
        [[c["check"], c["status"], c["detail"]] for c in data["checks"]],
    )

    out += [
        "## 3. The numbers reproduce, and the models are what they claim to be",
        "",
        "Targets and naive forecasts were rebuilt from the raw files with separate code; every "
        "model was refitted, its test predictions saved (`validation/predictions.csv.gz`), and "
        "each reproduced a second way: regressions and RBF kernels by scikit-learn, every neural "
        "network by a NumPy forward pass, every quantum circuit and the quantum kernel by "
        "PennyLane.",
        "",
    ]
    keys = list(dict.fromkeys(k for _, k, _ in cross))
    out += table(
        ["Model", "Rebuilt with", "Largest prediction gap over the four problems"],
        [
            [
                labels[k],
                next(v["against"] for _, key, v in cross if key == k),
                f"{max(v['largest_gap'] for _, key, v in cross if key == k):.1e}",
            ]
            for k in keys
        ],
    )
    out += ["Leakage tests, run on each of the four problems:", ""]
    for sentence in next(iter(repro["tasks"].values()))["leakage"]:
        passed = sum(r["leakage"][sentence] for r in repro["tasks"].values())
        out.append(f"- {sentence}: {passed} of {len(TASKS)} pass")
    out.append("")

    out += [
        "## 4. Could the test have seen a real advantage?",
        "",
        'A rule that never says "better" proves nothing unless it can. Three synthetic problems '
        "with a real advantage built in were run through the same code and rule:",
        "",
    ]
    for label, case in controls["positive"].items():
        winners = [labels[k] for k, v in case["models"].items() if v["verdict"] == "better"]
        out.append(
            f"- **{label}** (reference: {labels[case['reference_model']]}). Better: "
            + (", ".join(winners) or "none")
            + "."
        )
    out += ["", "Skill against the naive rule, and the verdict, on each synthetic problem:", ""]
    out += table(
        ["Model", *controls["positive"]],
        [
            [labels[k]]
            + [
                f"{case['models'][k]['skill_percent']:+.1f}% "
                f"{SHORT.get(case['models'][k]['verdict'], 'ref')}"
                for case in controls["positive"].values()
            ]
            for k in next(iter(controls["positive"].values()))["models"]
        ],
    )
    out += [
        f"**Placebo.** {placebo['replicates']} problems of pure noise: {placebo['false_better']} "
        f'false "better" in {placebo["comparisons"]} comparisons '
        f"({placebo['replicates_with_a_false_better']} of {placebo['replicates']} problems had "
        "any; the rule allows about 1 in 20).",
        "",
        "**What size of improvement the real test periods could detect** (80% power), as a share "
        "of the classical reference's loss:",
        "",
    ]
    out += table(
        ["Model", *(TITLES[t] for t in TASKS)],
        [
            [labels[k]]
            + [
                (
                    f"{against[k]['minimum_detectable_improvement_percent']:.1f}%"
                    if k in against
                    else "reference"
                )
                for against in (stats["tasks"][t]["against_reference"] for t in TASKS)
            ]
            for k in model_keys
        ],
    )

    out += [
        "## 5. Every model, every measure",
        "",
        "Skill is the percentage by which a model's squared error (Brier score for the "
        "recession) is below the naive rule's, with a 95% block-bootstrap interval. "
        '"vs classical" is the loss difference from the classical reference as a percentage of '
        "its loss (negative is more accurate), with the family-wise interval of the protocol at "
        "100,000 resamples. DM p / Holm is the Diebold-Mariano p-value before and after Holm's "
        "adjustment. MCS p is the Model Confidence Set p-value (20,000 resamples): below 0.10 "
        "the model is outside the 90% set of possible best models.",
        "",
    ]
    hit, total = recession_months()
    for task in TASKS:
        s = stats["tasks"][task]
        note = (
            f"{s['n_test']} test months, {s['from'][:7]} to {s['to'][:7]}. "
            f"Classical reference: {labels[s['reference_model']]}."
        )
        if task == "recession":
            note += (
                f" Only {hit} of the {total} months are recession months, so ratios such as "
                "skill have very wide, unstable intervals here."
            )
        if task == "market_return":
            note += (
                " The market's excess return was positive in "
                f"{s['share_of_months_up_percent']:.1f}% of test months."
            )
        extra = {
            "recession": [("log_loss", "Log loss", "{:.4f}"), ("roc_auc", "ROC AUC", "{:.3f}")],
            "market_return": [("sign_accuracy_percent", "Sign right", "{:.1f}%")],
        }.get(task, [])
        rows = []
        for key in model_keys:
            m = s["metrics"][key]
            a = s["against_reference"].get(key)
            against_text, dm_text = "reference", ""
            if a:
                per_unit = 0.0
                if a["difference"]:
                    per_unit = a["difference_percent_of_reference_loss"] / a["difference"]
                low, high = (per_unit * x for x in a["interval_by_block"]["12"])
                against_text = "0.0%"
                if per_unit:
                    against_text = (
                        f"{a['difference_percent_of_reference_loss']:+.1f}% "
                        f"[{low:+.1f}, {high:+.1f}]"
                    )
                dm_text = f"{a['dm_p_value']:.4f} / {a['dm_p_value_holm']:.4f}"
            low_skill, high_skill = m["skill_interval_95"]
            rows.append(
                [
                    labels[key],
                    f"{m['loss']:.5g}",
                    f"{m['root_loss']:.4g}",
                    f"{m['mean_absolute_error']:.4g}",
                    f"{m['skill_percent']:+.2f}% [{low_skill:+.1f}, {high_skill:+.1f}]",
                    against_text,
                    dm_text,
                    f"{m['mcs_p_value']:.3f}",
                    *(fmt.format(m[field]) for field, _, fmt in extra),
                ]
            )
        header = ["Model", "Loss", "Root loss", "MAE", "Skill vs naive [95%]"]
        header += ["vs classical [family-wise]", "DM p / Holm", "MCS p"]
        header += [title for _, title, _ in extra]
        out += [f"### {TITLES[task]}", "", note, ""]
        out += table(header, rows)

    out += [
        "## 6. Does the verdict survive a different analysis?",
        "",
        "Verdict against the classical reference: **B** better, W worse, · no detectable "
        "difference. Block 3 to 24 are the moving-block bootstrap with that block length and "
        "100,000 resamples; Diebold-Mariano uses a Newey-West variance (lag 11), the "
        "Harvey-Leybourne-Newbold correction and Holm's adjustment; 10 seeds averages ten fits "
        "instead of three; yearly refit re-estimates every model every 12 months on all data "
        "then available.",
        "",
    ]
    for task in TASKS:
        out += [f"### {TITLES[task]}", ""]
        out += table(
            ["Model", *analysis_names],
            [[labels[k], *(SHORT[v[n]] for n in analysis_names)] for k, v in matrix[task].items()],
        )

    out += [
        "### Yearly refit, against the strongest classical model of that analysis",
        "",
        "Refitting can change which classical model is strongest, so each advanced model is also "
        "compared with the classical model that had the lowest test loss under yearly refit. "
        "Picking it on the test months favours the classical side.",
        "",
    ]
    rows = []
    for task in TASKS:
        refit = expanding[task]
        compared = refit["against_strongest_classical"]
        for verdict in ("better", "worse"):
            found = [
                labels[k]
                for k, v in compared.items()
                if family[k] in ADVANCED and v["verdict_by_block"]["12"] == verdict
            ]
            rows.append(
                [
                    TITLES[task],
                    labels[refit["strongest_classical"]],
                    verdict,
                    ", ".join(found) or "none",
                ]
            )
    out += table(["Problem", "Strongest classical", "Verdict", "Advanced models"], rows)

    out += ["### The same, refitting every year: skill against the naive rule", ""]
    out += table(
        ["Model", *(f"{TITLES[t]} ({expanding[t]['origins']} refits)" for t in TASKS)],
        [
            [labels[k]]
            + [
                f"{stats['tasks'][t]['metrics'][k]['skill_percent']:+.1f}% → "
                f"{expanding[t]['skill_percent'][k]:+.1f}%"
                for t in TASKS
            ]
            for k in model_keys
        ],
    )
    out += ["Each cell reads: fitted once → refitted every year.", ""]
    out += ["### First and second half of each test period: skill against the naive rule", ""]
    out += table(
        ["Model", *(TITLES[t] for t in TASKS)],
        [
            [labels[k]]
            + [
                f"{stats['tasks'][t]['metrics'][k]['skill_percent_first_half']:+.1f}% / "
                f"{stats['tasks'][t]['metrics'][k]['skill_percent_second_half']:+.1f}%"
                for t in TASKS
            ]
            for k in model_keys
        ],
    )

    out += [
        "## 7. Does the quantum part help?",
        "",
        "Each quantum-containing model minus its classical control, in the problem's loss units "
        "(negative favours the quantum part). Intervals are at 98.75% (four comparisons per "
        "problem).",
        "",
    ]
    rows = []
    for task in TASKS:
        recorded_part = {q["model"]: q for q in record["tasks"][task]["quantum_part"]}
        ten = {q["model"]: q for q in seeds["tasks"][task]["quantum_part"]}
        refit = {q["model"]: q for q in expanding[task]["quantum_part"]}
        for q in stats["tasks"][task]["quantum_part"]:
            q10, qx = ten[q["model"]], refit[q["model"]]
            rows.append(
                [
                    TITLES[task],
                    f"{labels[q['model']]} vs {CONTROL_NAMES[q['control']]}",
                    recorded_part[q["model"]]["verdict"],
                    f"{q['difference']:+.4g} [{q['interval'][0]:+.4g}, {q['interval'][1]:+.4g}]",
                    f"{q10['difference']:+.4g} [{q10['ci_low']:+.4g}, {q10['ci_high']:+.4g}]",
                    f"{qx['difference']:+.4g} [{qx['interval'][0]:+.4g}, {qx['interval'][1]:+.4g}]",
                ]
            )
    header = ["Problem", "Comparison", "Recorded verdict", "3 seeds", "10 seeds", "Yearly refit"]
    out += table(header, rows)

    out += [
        "## 8. What this does not show",
        "",
        '- "No detectable difference" is not "equally good": section 4 gives the smallest '
        "improvement each test could have seen.",
        "- Four simulated qubits without noise. Nothing about quantum hardware or larger circuits.",
        "- Small networks with a small, equal tuning budget.",
        "- Latest revisions of the data, not what a forecaster saw at the time. The inflation "
        "problem treats month t's CPI as known when forecasting month t+1, although it is "
        "published about two weeks into month t+1 (the same for every model).",
        "- These test periods had been read by earlier studies here: exploratory, not "
        "confirmatory.",
        "- Checked by the same author and AI assistant that wrote the arena. The independent "
        "parts are other people's software (scikit-learn, PennyLane) and the publishers' data.",
        "",
        "## 9. Reproduce",
        "",
        "```bash",
        "python -m prometheus.orchestration.model_arena_run --output docs/arena/results.json",
        "python tools/validate_model_arena.py data --sources DIR     # see the tool's docstring",
        "python tools/validate_model_arena.py reproduce --sources DIR",
        "python tools/validate_model_arena.py statistics",
        "python tools/validate_model_arena.py seeds",
        "python tools/validate_model_arena.py controls",
        "python tools/validate_model_arena.py expanding --task recession   # and the other three",
        "python tools/report_model_arena.py",
        "```",
        "",
    ]
    return "\n".join(out)


def main() -> int:
    text = render(load_all())
    (ARENA / "VALIDATION.md").write_text(text, encoding="utf-8")
    print(f"wrote {ARENA / 'VALIDATION.md'} ({text.count(chr(10)) + 1} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
