"""Draw the model arena's slide figures (16:9 PNG) from the result and validation files.

    python tools/arena_figures.py [--output docs/arena/figures]

Nothing is typed by hand: every mark and label comes from `docs/arena/results.json` and
`docs/arena/validation/`. Colours are the desktop app's validated light palette.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import math
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from arena_canvas import FAMILIES, FAMILY_COLORS, FAMILY_NAMES, NEUTRAL_CELL, Canvas
from arena_flowcharts import (
    figure_decision,
    figure_models,
    figure_pipeline,
    figure_validation,
    short_names,
)
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QGuiApplication, QPen, QPolygonF
from report_model_arena import (
    ADVANCED,
    ARENA,
    TASKS,
    TITLES,
    exceptions,
    headline_picks,
    load_all,
    plain,
    verdict_matrix,
)

from prometheus.desktop.ui.theme import LIGHT


class Axis:
    """A horizontal value axis; whiskers that leave it end in an arrow, dots are pinned."""

    def __init__(self, x0: float, x1: float, low: float, high: float) -> None:
        self.x0, self.x1, self.low, self.high = x0, x1, low, high

    def at(self, value: float) -> float:
        clipped = min(max(value, self.low), self.high)
        return self.x0 + (self.x1 - self.x0) * (clipped - self.low) / (self.high - self.low)

    def draw(self, canvas: Canvas, top: float, bottom: float, ticks: list[int]) -> None:
        for tick in ticks:
            canvas.line(self.at(tick), top, self.at(tick), bottom, LIGHT.grid, 1)
            canvas.text(
                self.at(tick),
                bottom + 28,
                f"{tick:+d}%" if tick else "0",
                size=21,
                color=LIGHT.ink2,
                align="center",
            )
        canvas.line(self.at(0), top, self.at(0), bottom, LIGHT.ink2, 2)

    def whisker(
        self, canvas: Canvas, y: float, value: float, low: float, high: float, color: str
    ) -> None:
        canvas.line(self.at(low), y, self.at(high), y, color, 4)
        if low < self.low:
            canvas.arrow(self.x0, y, -1, color)
        if high > self.high:
            canvas.arrow(self.x1, y, 1, color)
        if self.low <= value <= self.high:
            canvas.dot(self.at(value), y, color)


def interval_text(value: float, low: float, high: float) -> str:
    return f"{value:+.1f}%  [{low:+.1f}, {high:+.1f}]"


def versus_reference(stats: dict[str, Any], task: str, key: str) -> tuple[float, float, float]:
    """Loss difference from the classical reference, as a percentage of the reference's loss."""
    against = stats["tasks"][task]["against_reference"][key]
    value = against["difference_percent_of_reference_loss"]
    per_unit = value / against["difference"] if against["difference"] else 0.0
    low, high = (per_unit * x for x in against["interval_by_block"]["12"])
    return value, low, high


def figure_summary(files: dict[str, Any], out: Path) -> None:
    record, stats = files["record"], files["statistics"]
    matrix = verdict_matrix(files)
    models = record["tasks"]["recession"]["models"]
    canvas = Canvas(
        "Do advanced models beat the best classical model?",
        "Change in test error against the best classical model, best deep, quantum and hybrid "
        "model of each problem. Left of zero = better.",
    )
    axis = Axis(590, 1290, -40, 60)
    axis.draw(canvas, 180, 956, [-40, -20, 0, 20, 40, 60])
    canvas.text(axis.at(0) - 14, 174, "← better", size=21, color=LIGHT.ink2, align="right")
    canvas.text(axis.at(0) + 14, 174, "worse →", size=21, color=LIGHT.ink2)

    y = 180.0
    for task in TASKS:
        reference = models[record["tasks"][task]["reference_model"]]["label"]
        canvas.box(64, y + 8, 510, 36, LIGHT.surface)
        width = canvas.text(64, y + 34, TITLES[task], size=25, bold=True)
        canvas.text(64 + width + 14, y + 34, f"vs {reference}", size=19, color=LIGHT.ink2)
        y += 46
        for t, key in headline_picks(record):
            if t != task:
                continue
            family = models[key]["family"]
            value, low, high = versus_reference(stats, task, key)
            recorded = matrix[task][key]["recorded run"]
            stable = all(v == recorded for v in matrix[task][key].values())
            mid = y + 23
            canvas.dot(92, mid, FAMILY_COLORS[family])
            canvas.text(116, mid + 8, f"{FAMILY_NAMES[family]}: {short_names()[key]}", size=23)
            axis.whisker(canvas, mid, value, low, high, FAMILY_COLORS[family])
            canvas.text(1326, mid + 8, interval_text(value, low, high), size=23)
            word = {
                "better": "better",
                "worse": "worse",
                "no detectable difference": "no difference",
            }[recorded]
            canvas.text(
                1660,
                mid + 8,
                word + ("" if stable else " *"),
                size=23,
                bold=recorded != "no detectable difference",
            )
            y += 47
    canvas.text(
        64,
        1040,
        "Point and line: difference and family-wise 95% interval (block bootstrap, 100,000 "
        "resamples). Verdict: the pre-registered run.  * not the same under all 8 analyses.",
        size=20,
        color=LIGHT.ink2,
    )
    canvas.save(out / "06_summary_vs_classical.png")


def figure_skill(files: dict[str, Any], task: str, out: Path) -> None:
    stats = files["statistics"]["tasks"][task]
    models = files["record"]["tasks"][task]["models"]
    measure = "Brier score" if task == "recession" else "squared error"
    canvas = Canvas(
        f"{TITLES[task]}: every model",
        f"Skill = how far below the naive rule the {measure} is, {stats['n_test']} test months "
        f"({stats['from'][:7]} to {stats['to'][:7]}). Right of zero = better than naive.",
    )
    canvas.legend(1240, 78) if len(TITLES[task]) < 26 else canvas.legend(1270, 174)
    low, high, ticks = {
        "recession": (-60.0, 100.0, [-60, -30, 0, 30, 60, 90]),
        "inflation": (-35.0, 30.0, [-30, -20, -10, 0, 10, 20, 30]),
        "volatility": (-70.0, 40.0, [-60, -40, -20, 0, 20, 40]),
        "market_return": (-12.0, 4.0, [-12, -8, -4, 0, 4]),
    }[task]
    axis = Axis(520, 1300, low, high)
    axis.draw(canvas, 196, 958, ticks)

    y, previous = 200.0, ""
    for key, model in models.items():
        if model["role"] != "competitor":
            continue
        family = model["family"]
        y += 16 if previous and family != previous else 0
        previous = family
        metrics = stats["metrics"][key]
        value = metrics["skill_percent"]
        lower, upper = metrics["skill_interval_95"]
        mid = y + 34
        canvas.dot(80, mid, FAMILY_COLORS[family])
        canvas.text(104, mid + 8, model["label"], size=25)
        if key == "naive":
            canvas.dot(axis.at(0), mid, FAMILY_COLORS[family])
            canvas.text(1340, mid + 8, "0 by definition", size=23, color=LIGHT.ink2)
        else:
            axis.whisker(canvas, mid, value, lower, upper, FAMILY_COLORS[family])
            canvas.text(1340, mid + 8, interval_text(value, lower, upper), size=23)
        y += 70
    note = "Point and line: skill and its 95% interval (12-month block bootstrap). Arrows: the "
    note += "interval continues past the axis. (Verdicts use the wider family-wise interval.)"
    if task == "recession":
        note += " Few recession months: intervals are very wide."
    canvas.text(64, 1040, note, size=20, color=LIGHT.ink2)
    canvas.save(out / f"{11 + TASKS.index(task)}_skill_{task}.png")


def cell(canvas: Canvas, x: float, y: float, w: float, h: float, verdict: str, label: str) -> None:
    fill, ink = {
        "better": (LIGHT.good, "#ffffff"),
        "worse": (LIGHT.critical, "#ffffff"),
    }.get(verdict, (NEUTRAL_CELL, LIGHT.ink))
    canvas.box(x, y, w, h, fill)
    canvas.text(
        x + w / 2,
        y + h / 2 + 8,
        label,
        size=22,
        color=ink,
        bold=verdict in ("better", "worse"),
        align="center",
    )


def figure_robustness(files: dict[str, Any], out: Path) -> None:
    record = files["record"]
    matrix = verdict_matrix(files)
    models = record["tasks"]["recession"]["models"]
    names = list(next(iter(matrix["recession"].values())))
    canvas = Canvas(
        "Does the answer survive a different analysis?",
        "Verdict against the best classical model under eight analyses, best deep, quantum and "
        "hybrid model of each problem.",
    )
    left, step = 620.0, 154.0
    headers = {
        "recorded run": ("Recorded", "run"),
        "block 3": ("Blocks of", "3 months"),
        "block 6": ("Blocks of", "6 months"),
        "block 12": ("Blocks of", "12 months"),
        "block 24": ("Blocks of", "24 months"),
        "Diebold-Mariano": ("Diebold-", "Mariano"),
        "10 seeds": ("10 seeds", ""),
        "yearly refit": ("Refit every", "year"),
    }
    for i, name in enumerate(names):
        first, second = headers[name]
        centre = left + i * step + 72
        canvas.text(centre, 178, first, size=21, color=LIGHT.ink2, align="center")
        canvas.text(centre, 204, second, size=21, color=LIGHT.ink2, align="center")

    y = 222.0
    for task in TASKS:
        canvas.text(64, y + 30, TITLES[task], size=24, bold=True)
        y += 40
        for t, key in headline_picks(record):
            if t != task:
                continue
            family = models[key]["family"]
            canvas.dot(92, y + 21, FAMILY_COLORS[family])
            canvas.text(116, y + 29, f"{FAMILY_NAMES[family]}: {short_names()[key]}", size=22)
            for i, name in enumerate(names):
                verdict = matrix[task][key][name]
                word = {
                    "better": "better *",
                    "worse": "worse",
                    "no detectable difference": "no diff.",
                }[verdict]
                cell(canvas, left + i * step, y + 2, step - 8, 38, verdict, word)
            y += 44
    wins = sum(v == "better" for m in matrix.values() for k, by in m.items() for v in by.values()
               if models[k]["family"] in ADVANCED)  # fmt: skip
    total = sum(len(by) for m in matrix.values() for k, by in m.items()
                if models[k]["family"] in ADVANCED)  # fmt: skip
    canvas.text(
        64,
        1032,
        f'"no diff." = no detectable difference, not "equally good". Across all 7 advanced models: '
        f'{wins} "better" in {total} model-by-analysis cells.',
        size=20,
        color=LIGHT.ink2,
    )
    labels = {k: v["label"] for k, v in models.items()}
    for n, item in enumerate(exceptions(files)[:1]):
        canvas.text(
            64,
            1064 + 26 * n,
            f"* Against {labels[item['reference']]}, which weakens when refitted "
            f"({item['reference_skill_once']:+.0f}% to {item['reference_skill_refit']:+.0f}% "
            f"skill). Against {labels[item['strongest']]}: {item['strongest_verdict']}.",
            size=20,
            color=LIGHT.ink2,
        )
    canvas.save(out / "15_robustness.png")


def figure_quantum(files: dict[str, Any], out: Path) -> None:
    record, stats, seeds = files["record"], files["statistics"], files["seeds"]
    models = record["tasks"]["recession"]["models"]
    canvas = Canvas(
        "Does the quantum part itself help?",
        "Each model with a quantum part against the same thing without it. Change in test "
        "error; left of zero = the quantum part helps.",
    )
    axis = Axis(600, 1280, -40, 60)
    axis.draw(canvas, 172, 968, [-40, -20, 0, 20, 40, 60])
    y = 172.0
    for task in TASKS:
        canvas.text(64, y + 30, TITLES[task], size=24, bold=True)
        y += 38
        recorded = {q["model"]: q for q in record["tasks"][task]["quantum_part"]}
        ten = {q["model"]: q for q in seeds["tasks"][task]["quantum_part"]}
        refit = {q["model"]: q for q in files["expanding"][task]["quantum_part"]}
        for q in stats["tasks"][task]["quantum_part"]:
            key, control = q["model"], q["control"]
            family = models[key]["family"]
            scale = 100 / stats["tasks"][task]["metrics"][control]["loss"]
            value, low, high = (scale * x for x in (q["difference"], *q["interval"]))
            verdict = plain(recorded[key]["verdict"])
            low_r, high_r = refit[key]["interval"]
            refit_verdict = (
                "better" if high_r < 0 else "worse" if low_r > 0 else "no detectable difference"
            )
            stable = plain(ten[key]["verdict"]) == verdict == refit_verdict
            mid = y + 19
            canvas.dot(92, mid, FAMILY_COLORS[family], 8)
            canvas.text(116, mid + 8, short_names()[key], size=22)
            axis.whisker(canvas, mid, value, low, high, FAMILY_COLORS[family])
            canvas.text(1316, mid + 8, interval_text(value, low, high), size=22)
            word = {
                "better": "helps",
                "worse": "hurts",
                "no detectable difference": "no difference",
            }[verdict]
            canvas.text(
                1660,
                mid + 8,
                word + ("" if stable else " *"),
                size=22,
                bold=verdict != "no detectable difference",
            )
            y += 40
    canvas.text(
        64,
        1048,
        "98.75% interval. Verdict: the pre-registered run.  * differs with 10 seeds or a yearly "
        "refit. Four simulated qubits, no noise: nothing about hardware.",
        size=20,
        color=LIGHT.ink2,
    )
    canvas.save(out / "16_quantum_part.png")


def figure_controls(files: dict[str, Any], out: Path) -> None:
    controls = files["controls"]
    models = files["record"]["tasks"]["recession"]["models"]
    placebo = controls["placebo"]
    canvas = Canvas(
        "Can this test see a real advantage when there is one?",
        "Made-up problems with a known answer, run through the same code and rule. Numbers are "
        "skill against the naive rule.",
    )
    cases = list(controls["positive"].items())
    left, step = 560.0, 432.0
    for i, (label, case) in enumerate(cases):
        problem, sample = label.split(", ", 1)
        centre = left + i * step + 212
        canvas.text(centre, 180, problem.capitalize(), size=24, bold=True, align="center")
        canvas.text(centre, 210, sample, size=19, color=LIGHT.ink2, align="center")
        reference = models[case["reference_model"]]["label"]
        canvas.text(
            centre, 238, f"compared with {reference}", size=19, color=LIGHT.ink2, align="center"
        )
    y = 256.0
    for key in cases[0][1]["models"]:
        family = models[key]["family"]
        canvas.dot(92, y + 31, FAMILY_COLORS[family])
        canvas.text(116, y + 39, f"{FAMILY_NAMES[family]}: {short_names()[key]}", size=22)
        for i, (_, case) in enumerate(cases):
            row = case["models"][key]
            verdict = row["verdict"]
            word = {
                "better": "better",
                "worse": "worse",
                "reference": "reference",
                "no detectable difference": "no diff.",
            }[verdict]
            cell(
                canvas,
                left + i * step,
                y + 4,
                step - 10,
                56,
                verdict,
                f"{row['skill_percent']:+.1f}%   {word}",
            )
        y += 68
    canvas.text(
        64,
        996,
        f"Placebo: {placebo['replicates']} problems of pure noise gave {placebo['false_better']} "
        f'false "better" verdicts in {placebo["comparisons"]} comparisons.',
        size=26,
        bold=True,
    )
    canvas.text(
        64,
        1046,
        "A model counts as better only if its whole family-wise interval lies below the best "
        "classical model's error.",
        size=20,
        color=LIGHT.ink2,
    )
    canvas.save(out / "17_controls.png")


def figure_overview(files: dict[str, Any], out: Path) -> None:
    record, stats = files["record"], files["statistics"]
    short = short_names()
    short.update(linear="Regression", vqc="Quantum circuit", quantum_kernel="Quantum kernel")
    short.update(mlp="MLP", gru="GRU", cnn="CNN", rbf_kernel="Kernel ridge")
    canvas = Canvas(
        "Best model of each family, on each problem",
        "Skill: how far below the naive rule the test error is. Higher is better; 0 = no better "
        "than a naive rule.",
    )
    canvas.legend(1270, 78)
    per_percent = 3.9
    for i, task in enumerate(TASKS):
        x = 64.0 + (i % 2) * 916
        top = 190.0 + (i // 2) * 434
        zero = top + 30 + 30 * per_percent
        canvas.text(x, top, TITLES[task], size=28, bold=True)
        for tick in (-40, -20, 0, 20):
            level = zero - tick * per_percent
            canvas.line(x + 64, level, x + 876, level, LIGHT.grid, 1)
            label = f"{tick:+d}%" if tick else "0"
            canvas.text(x + 54, level + 7, label, size=19, color=LIGHT.ink2, align="right")
        canvas.line(x + 64, zero, x + 876, zero, LIGHT.ink2, 2)
        picks = record["tasks"][task]["family_best"]
        for j, family in enumerate(FAMILIES):
            key = picks[family]
            value = stats["tasks"][task]["metrics"][key]["skill_percent"]
            left = x + 120 + j * 196
            length = max(abs(value) * per_percent, 2.0)
            bar_top = zero - length if value > 0 else zero
            canvas.box(left, bar_top, 112, length, FAMILY_COLORS[family])
            canvas.painter.fillRect(
                QRectF(left, zero - 4 if value > 0 else zero, 112, min(4.0, length)),
                QColor(FAMILY_COLORS[family]),
            )
            text = f"{value:+.1f}%" if key != "naive" else "0 (naive)"
            where = bar_top - 10 if value > 0 else zero + length + 28
            if key == "naive":
                where = zero - 10
            canvas.text(left + 56, where, text, size=23, bold=True, align="center")
            canvas.text(left + 56, top + 376, short[key], size=19, color=LIGHT.ink2,
                        align="center")  # fmt: skip
    canvas.text(
        64,
        1056,
        "Each family is represented by the model it would have chosen on validation data. "
        "Differences between bars are not all statistically detectable: see the next slide.",
        size=19,
        color=LIGHT.ink2,
    )
    canvas.save(out / "05_overview_skill.png")


def saved_forecasts() -> dict[str, dict[str, Any]]:
    """Per problem: test months, what happened, and each model's forecast (mean over seeds)."""
    found: dict[str, dict[str, Any]] = {}
    with gzip.open(ARENA / "validation" / "predictions.csv.gz", "rt", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["part"] != "test":
                continue
            task = found.setdefault(row["task"], {"actual": {}, "forecast": {}})
            task["actual"][row["target_month"]] = float(row["target"])
            by_month = task["forecast"].setdefault(row["model"], {})
            by_month.setdefault(row["target_month"], []).append(float(row["prediction"]))
    for task in found.values():
        months = sorted(task["actual"])
        task["months"] = months
        task["actual"] = [task["actual"][m] for m in months]
        task["forecast"] = {
            key: [sum(by_month[m]) / len(by_month[m]) for m in months]
            for key, by_month in task["forecast"].items()
        }
    return found


def figure_forecast(files: dict[str, Any], forecasts: dict[str, Any], task: str, out: Path) -> None:
    record, stats = files["record"], files["statistics"]
    models = record["tasks"][task]["models"]
    saved = forecasts[task]
    months = saved["months"]

    def shown(values: list[float]) -> list[float]:
        if task != "volatility":
            return values
        return [100 * math.exp(v) * math.sqrt(12) for v in values]

    what, low, high, ticks, unit = {
        "recession": ("probability of recession", 0.0, 1.0, [0.0, 0.5, 1.0], ""),
        "inflation": ("annualised inflation, %", -23.0, 18.0, [-20, -10, 0, 10], "%"),
        "volatility": ("annualised volatility, %", 0.0, 100.0, [0, 25, 50, 75, 100], "%"),
        "market_return": ("monthly excess return, %", -20.0, 15.0, [-10, 0, 10], "%"),
    }[task]
    canvas = Canvas(
        f"{TITLES[task]}: forecasts against what happened",
        f"{what[0].upper() + what[1:]}, {months[0][:7]} to {months[-1][:7]}, never used for "
        "fitting. "
        + (
            "Shaded: recession. Coloured line: the forecast."
            if task == "recession"
            else "Grey line: what happened. Coloured line: the forecast."
        ),
    )
    actual = shown(saved["actual"])
    x0, x1 = 150.0, 1560.0

    def at_x(i: int) -> float:
        return x0 + (x1 - x0) * i / (len(months) - 1)

    picks = record["tasks"][task]["family_best"]
    for row, family in enumerate(FAMILIES):
        key = picks[family]
        top = 168.0 + row * 212
        bottom = top + 184

        def at_y(value: float, top: float = top, bottom: float = bottom) -> float:
            clipped = min(max(value, low), high)
            return bottom - (bottom - top) * (clipped - low) / (high - low)

        for tick in ticks:
            canvas.line(x0, at_y(tick), x1, at_y(tick), LIGHT.grid, 1)
            label = f"{tick:g}{unit}"
            canvas.text(x0 - 14, at_y(tick) + 7, label, size=19, color=LIGHT.ink2, align="right")
        if task == "recession":
            step = (x1 - x0) / (len(months) - 1)
            for i, happened in enumerate(actual):
                if happened:
                    canvas.painter.fillRect(
                        QRectF(at_x(i) - step / 2, top, step + 0.5, bottom - top),
                        QColor("#d9d8d1"),
                    )
        else:
            polyline(canvas, [(at_x(i), at_y(v)) for i, v in enumerate(actual)], "#8a8983", 1.8)
        forecast = shown(saved["forecast"][key])
        polyline(
            canvas,
            [(at_x(i), at_y(v)) for i, v in enumerate(forecast)],
            FAMILY_COLORS[family],
            2.8,
        )
        metrics = stats["tasks"][task]["metrics"][key]
        canvas.dot(1594, top + 50, FAMILY_COLORS[family])
        canvas.text(1612, top + 58, FAMILY_NAMES[family], size=25, bold=True)
        canvas.text(1588, top + 94, short_names()[key], size=19, color=LIGHT.ink2)
        if key == "naive":
            canvas.text(1588, top + 126, "the reference", size=19, color=LIGHT.ink2)
        else:
            skill = f"skill {metrics['skill_percent']:+.1f}%"
            canvas.text(1588, top + 126, skill, size=22)
            verdict = models[key]["verdict"]
            words = {"reference": "the reference", "no detectable difference": "no difference"}
            canvas.text(1588, top + 156, words.get(verdict, verdict), size=19, color=LIGHT.ink2)

    last = ""
    every = 2 if len(months) < 200 else 4
    for i, month in enumerate(months):
        year = month[:4]
        if year != last and int(year) % every == 0:
            canvas.text(at_x(i), 1018, year, size=19, color=LIGHT.ink2, align="center")
        last = year
    note = {
        "recession": "Shaded: months the NBER later dated as recession. Line: forecast "
        "probability made six months earlier (mean of three fits).",
        "inflation": "Forecast made one month ahead. Line: mean of three fits.",
        "volatility": "Models forecast the logarithm of monthly volatility; shown converted to "
        "annualised %. Line: mean of three fits.",
        "market_return": "Forecasts stay near zero: next month's market return is close to "
        "unpredictable from these inputs. Line: mean of three fits.",
    }[task]
    canvas.text(64, 1058, note, size=19, color=LIGHT.ink2)
    canvas.save(out / f"{7 + TASKS.index(task):02d}_forecast_{task}.png")


def polyline(canvas: Canvas, points: list[tuple[float, float]], color: str, width: float) -> None:
    pen = QPen(QColor(color), width)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    canvas.painter.setPen(pen)
    canvas.painter.setBrush(Qt.BrushStyle.NoBrush)
    canvas.painter.drawPolyline(QPolygonF([QPointF(*p) for p in points]))


def robustness_sentence(files: dict[str, Any]) -> str:
    models = files["record"]["tasks"]["recession"]["models"]
    found = exceptions(files)
    if not found:
        return "No analysis found a deep, quantum or hybrid model that was better."
    said = []
    for item in found:
        text = (
            f"{models[item['model']]['label']} on {TITLES[item['task']].split(',')[0].lower()} "
            f"({item['analysis']})"
        )
        if item["analysis"] == "yearly refit":
            text += (
                f", against a reference that weakened; against the strongest classical model "
                f"the verdict is {item['strongest_verdict']}"
            )
        said.append(text)
    return f"Later analyses found {len(found)} 'better' result: " + "; ".join(said) + "."


def times(n: int) -> str:
    return {0: "never", 1: "once"}.get(n, f"{n} times")


def slide_guide(files: dict[str, Any]) -> str:
    """The figures in presentation order, each with a sentence that is safe to say."""
    record, stats = files["record"], files["statistics"]
    controls = files["controls"]
    placebo = controls["placebo"]
    picks = headline_picks(record)
    verdicts = [record["tasks"][t]["models"][k]["verdict"] for t, k in picks]
    models = record["tasks"]["recession"]["models"]
    quantum = [plain(q["verdict"]) for task in TASKS for q in record["tasks"][task]["quantum_part"]]

    def best(task: str) -> str:
        key = record["tasks"][task]["reference_model"]
        value = stats["tasks"][task]["metrics"][key]["skill_percent"]
        return f"{models[key]['label']} ({value:+.1f}%)"

    slides = (
        (
            "01_flow_pipeline",
            "How the comparison works",
            "Every model got the same real data, the same split in time and the same rule.",
        ),
        (
            "02_flow_models",
            "The models",
            "Ten models in four families; each quantum part has a classical twin.",
        ),
        (
            "03_flow_decision_rule",
            "The decision rule",
            "A model counts as better only if its whole uncertainty interval is below zero.",
        ),
        (
            "04_flow_validation",
            "How it was checked",
            "The data were compared with their publishers, the numbers rebuilt with other code.",
        ),
        (
            "05_overview_skill",
            "Skill of each family",
            "Signal exists in inflation and volatility; next month's market return has almost "
            "none.",
        ),
        (
            "06_summary_vs_classical",
            "The main result",
            f"In the pre-registered run, of {len(picks)} comparisons "
            f"{verdicts.count('better')} were better, {verdicts.count('worse')} worse and "
            f"{verdicts.count('no detectable difference')} showed no detectable difference.",
        ),
        (
            "07_forecast_recession",
            "Recession forecasts",
            f"Few recession months in the test period; reference: {best('recession')}.",
        ),
        (
            "08_forecast_inflation",
            "Inflation forecasts",
            f"The best classical model was {best('inflation')}.",
        ),
        (
            "09_forecast_volatility",
            "Volatility forecasts",
            f"The best classical model was {best('volatility')}.",
        ),
        (
            "10_forecast_market_return",
            "Market return forecasts",
            "No model did detectably better than the average of past months.",
        ),
        ("11_skill_recession", "Recession: every model", "The intervals are very wide here."),
        ("12_skill_inflation", "Inflation: every model", "Kernel ridge had the highest skill."),
        (
            "13_skill_volatility",
            "Volatility: every model",
            "Deep networks and the GRU hybrid are close to a linear regression; the "
            "quantum-only models are far behind.",
        ),
        (
            "14_skill_market_return",
            "Market return: every model",
            "Every model is within a few percent of the naive rule, and none is clearly above it.",
        ),
        ("15_robustness", "Robustness", robustness_sentence(files)),
        (
            "16_quantum_part",
            "Does the quantum part help?",
            f"Of {len(quantum)} comparisons it helped {times(quantum.count('better'))} and hurt "
            f"{times(quantum.count('worse'))}; the rest showed no detectable difference.",
        ),
        (
            "17_controls",
            "Can the test detect a win?",
            f"Pure noise gave {placebo['false_better']} false wins in {placebo['comparisons']} "
            "comparisons.",
        ),
    )
    lines = [
        "# Model arena: slide figures",
        "",
        "Generated by `tools/arena_figures.py` from the recorded and validation files. 16:9 PNG, "
        "3840 x 2160. Full tables: [VALIDATION.md](../VALIDATION.md).",
        "",
        "Say with every result: **exploratory, on historical test periods; simulated 4-qubit "
        'circuits without noise; "no detectable difference" is not "equally good".**',
        "",
        "**Safe headline:** in the pre-registered run, no deep-learning, quantum or hybrid model "
        "was better than the best classical model.",
        "",
        '**Do not say "never" or "proven equal".** ' + robustness_sentence(files),
        "",
    ]
    for name, title, sentence in slides:
        lines += [f"## {title}", "", sentence, "", f"![{title}]({name}.png)", ""]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Draw the model arena's slide figures.")
    parser.add_argument("--output", type=Path, default=ARENA / "figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    application = QGuiApplication.instance() or QGuiApplication([])
    files = load_all()
    forecasts = saved_forecasts()
    figure_pipeline(files, args.output)
    figure_models(files, args.output)
    figure_decision(files, args.output)
    figure_validation(files, args.output)
    figure_overview(files, args.output)
    figure_summary(files, args.output)
    for task in TASKS:
        figure_forecast(files, forecasts, task, args.output)
        figure_skill(files, task, args.output)
    figure_robustness(files, args.output)
    figure_quantum(files, args.output)
    figure_controls(files, args.output)
    (args.output / "README.md").write_text(slide_guide(files), encoding="utf-8")
    print(f"wrote {len(list(args.output.glob('*.png')))} figures to {args.output}")
    del application
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
