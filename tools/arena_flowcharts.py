"""The model arena's four flowcharts, drawn on the same canvas as its charts.

Numbers inside the boxes (sample sizes, verdict counts, check results) come from the result and
validation files; `tools/arena_figures.py` calls these.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from arena_canvas import FAMILIES, FAMILY_COLORS, FAMILY_NAMES, Canvas
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPen, QPolygonF
from report_model_arena import (
    ADVANCED,
    TASKS,
    TITLES,
    exceptions,
    headline_picks,
    verdict_matrix,
)

from prometheus.desktop.ui.theme import LIGHT

CARD = LIGHT.input_background


def node(
    canvas: Canvas,
    x: float,
    y: float,
    width: float,
    height: float,
    title: str,
    lines: Sequence[str] = (),
    *,
    accent: str | None = None,
    fill: str = CARD,
    ink: str = LIGHT.ink,
    dashed: bool = False,
    title_size: int = 24,
    line_size: int = 19,
) -> None:
    """A box with a centred title and lines, vertically centred."""
    pen = QPen(QColor(accent or LIGHT.baseline), 3 if accent else 2)
    if dashed:
        pen.setStyle(Qt.PenStyle.DashLine)
    canvas.painter.setPen(pen)
    canvas.painter.setBrush(QColor(fill))
    canvas.painter.drawRoundedRect(QRectF(x, y, width, height), 10, 10)
    step = line_size + 9
    block = title_size + step * len(lines)
    cursor = y + (height - block) / 2 + title_size * 0.82
    centre = x + width / 2
    canvas.text(centre, cursor, title, size=title_size, color=ink, bold=True, align="center")
    cursor += 6
    for line in lines:
        cursor += step
        colour = ink if ink != LIGHT.ink else LIGHT.ink2
        canvas.text(centre, cursor, line, size=line_size, color=colour, align="center")


def connector(canvas: Canvas, *points: tuple[float, float], head: bool = True) -> None:
    """A polyline ending in an arrow head."""
    for start, end in zip(points[:-1], points[1:], strict=True):
        canvas.line(*start, *end, LIGHT.ink2, 2.5)
    if not head:
        return
    (x0, y0), (x1, y1) = points[-2], points[-1]
    length = max(((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5, 1e-9)
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    canvas.painter.setPen(Qt.PenStyle.NoPen)
    canvas.painter.setBrush(QColor(LIGHT.ink2))
    canvas.painter.drawPolygon(
        QPolygonF(
            [
                QPointF(x1, y1),
                QPointF(x1 - 14 * ux - 7 * uy, y1 - 14 * uy + 7 * ux),
                QPointF(x1 - 14 * ux + 7 * uy, y1 - 14 * uy - 7 * ux),
            ]
        )
    )


def diamond(canvas: Canvas, cx: float, cy: float, width: float, height: float, *lines: str) -> None:
    canvas.painter.setPen(QPen(QColor(LIGHT.ink2), 2))
    canvas.painter.setBrush(QColor(CARD))
    canvas.painter.drawPolygon(
        QPolygonF(
            [
                QPointF(cx, cy - height / 2),
                QPointF(cx + width / 2, cy),
                QPointF(cx, cy + height / 2),
                QPointF(cx - width / 2, cy),
            ]
        )
    )
    y = cy - 14 * (len(lines) - 1) + 8
    for line in lines:
        canvas.text(cx, y, line, size=22, bold=True, align="center")
        y += 28


def figure_pipeline(files: dict[str, Any], out: Path) -> None:
    record = files["record"]
    canvas = Canvas(
        "How the comparison works",
        "Every model gets the same data, the same split in time, the same tuning budget and the "
        "same decision rule.",
    )
    sources = {
        "recession": ("US macro, monthly: GDP, claims,", "fed funds, M2, NASDAQ; NBER dates"),
        "inflation": ("US consumer price index,", "monthly"),
        "volatility": ("S&P 500 daily closing prices", "turned into monthly volatility"),
        "market_return": ("Ken French's market, size and", "value factors, monthly"),
    }
    for x, heading in (
        (64, "1. Real data"),
        (470, "2. Split in time, never shuffled"),
        (990, "3. Same contest"),
        (1456, "4. One rule"),
    ):
        canvas.text(x, 186, heading, size=26, bold=True)

    for i, task in enumerate(TASKS):
        y = 208.0 + i * 204
        item = record["tasks"][task]
        node(canvas, 64, y, 350, 170, TITLES[task].split(",")[0], sources[task], title_size=23)
        connector(canvas, (414, y + 85), (466, y + 85))
        node(canvas, 470, y, 470, 170, "")
        parts = (item["n_train"], item["n_validation"], item["n_test"])
        x = 488.0
        for name, months, fill in zip(
            ("train", "validation", "test"),
            parts,
            ("#d9d8d1", "#b9b8ae", LIGHT.accent),
            strict=True,
        ):
            width = 434 * months / sum(parts)
            canvas.box(x, y + 26, width - 3, 40, fill)
            canvas.text(x + width / 2, y + 94, name, size=19, color=LIGHT.ink2, align="center")
            canvas.text(x + width / 2, y + 120, f"{months}", size=21, bold=True, align="center")
            x += width
        canvas.text(
            705,
            y + 152,
            f"months; test {item['test_from'][:7]} to {item['test_to'][:7]}",
            size=19,
            color=LIGHT.ink2,
            align="center",
        )
        connector(canvas, (940, y + 85), (986, y + 85))

    node(canvas, 990, 208, 400, 782, "")
    y = 250.0
    models = record["tasks"]["recession"]["models"]
    short = short_names()
    for family in FAMILIES:
        canvas.dot(1028, y - 8, FAMILY_COLORS[family])
        canvas.text(1048, y, FAMILY_NAMES[family], size=25, bold=True)
        y += 34
        for key, model in models.items():
            if model["role"] == "competitor" and model["family"] == family:
                canvas.text(1048, y, short[key], size=21, color=LIGHT.ink2)
                y += 29
        y += 22
    canvas.line(1020, y - 14, 1360, y - 14, LIGHT.grid, 2)
    for line in (
        "+ 4 classical twins of the models",
        "with a quantum part (no contest)",
        "",
        "Networks: 3 learning rates, 3 seeds.",
        "Every choice made on validation data",
    ):
        y += 27
        canvas.text(1048, y, line, size=20, color=LIGHT.ink2)

    connector(canvas, (1390, 300), (1452, 300))
    node(
        canvas,
        1456,
        208,
        400,
        184,
        "Error on test months",
        ("each model minus the", "best classical model,", "month by month"),
    )
    connector(canvas, (1656, 392), (1656, 438))
    node(
        canvas,
        1456,
        442,
        400,
        184,
        "Block bootstrap",
        ("12-month blocks, 5,000", "resamples, corrected for", "9 comparisons"),
    )
    connector(canvas, (1656, 626), (1656, 672))
    node(
        canvas,
        1456,
        676,
        400,
        130,
        "Verdict",
        ("better, worse, or no", "detectable difference"),
    )
    connector(canvas, (1656, 806), (1656, 852))
    node(
        canvas,
        1456,
        856,
        400,
        134,
        "Then checked again",
        ("five ways (see the", "validation flowchart)"),
        accent=LIGHT.accent,
    )
    canvas.save(out / "01_flow_pipeline.png")


def short_names() -> dict[str, str]:
    return {
        "naive": "Naive rule",
        "linear": "Linear / logistic regression",
        "rbf_kernel": "Kernel ridge (RBF)",
        "mlp": "Neural network (MLP)",
        "gru": "Recurrent network (GRU)",
        "cnn": "Convolutional network",
        "vqc": "Variational quantum circuit",
        "quantum_kernel": "Quantum kernel ridge",
        "hybrid_mlp": "MLP + quantum layer",
        "hybrid_gru": "GRU + quantum layer",
    }


def figure_models(files: dict[str, Any], out: Path) -> None:
    canvas = Canvas(
        "The models in the contest",
        "Ten models compete. Each model with a quantum part also has a classical twin, to show "
        "what the quantum part adds.",
    )
    columns: dict[str, list[tuple[str, tuple[str, ...], tuple[str, ...]]]] = {
        "classical": [
            ("Naive rule", ("base rate, past average", "or last value"), ()),
            ("Linear / logistic", ("regression with a", "penalty"), ()),
            ("Kernel ridge (RBF)", ("non-linear,", "no network"), ()),
        ],
        "deep": [
            ("MLP", ("two hidden layers", "(32 and 16 units)"), ()),
            ("GRU", ("recurrent network,", "reads months in order"), ()),
            ("1-D CNN", ("two convolutions", "over time"), ()),
        ],
        "quantum": [
            (
                "Variational circuit",
                ("4 qubits, 2 layers,", "data re-uploading"),
                ("small network, same", "4 inputs"),
            ),
            (
                "Quantum kernel",
                ("overlap of 4-qubit", "states, then ridge"),
                ("RBF kernel, same", "4 inputs"),
            ),
        ],
        "hybrid": [
            (
                "MLP + quantum",
                ("network, 4-qubit", "layer, output"),
                ("classical layer where", "the circuit was"),
            ),
            (
                "GRU + quantum",
                ("GRU, 4-qubit", "layer, output"),
                ("classical layer where", "the circuit was"),
            ),
        ],
    }
    for i, family in enumerate(FAMILIES):
        x = 64.0 + i * 458
        color = FAMILY_COLORS[family]
        canvas.box(x, 164, 418, 10, color)
        canvas.text(x + 209, 214, FAMILY_NAMES[family], size=30, bold=True, align="center")
        y = 240.0
        for title, lines, twin in columns[family]:
            if twin:
                node(
                    canvas, x, y, 418, 140, title, lines, accent=color, title_size=25, line_size=21
                )
                connector(canvas, (x + 209, y + 140), (x + 209, y + 172), head=False)
                node(canvas, x + 30, y + 172, 358, 126, "Classical twin", twin, dashed=True,
                     title_size=21, line_size=19)  # fmt: skip
                y += 340
            else:
                node(
                    canvas, x, y, 418, 190, title, lines, accent=color, title_size=27, line_size=22
                )
                y += 226
    canvas.text(
        64,
        982,
        "Quantum-only models and their twins read four principal components of the inputs (one per "
        "qubit). Circuits are simulated exactly, without noise.",
        size=22,
        color=LIGHT.ink2,
    )
    canvas.text(
        64,
        1022,
        "Twins do not compete: the question they answer is whether the quantum part adds anything.",
        size=22,
        color=LIGHT.ink2,
    )
    canvas.save(out / "02_flow_models.png")


def figure_decision(files: dict[str, Any], out: Path) -> None:
    record = files["record"]
    verdicts = [
        record["tasks"][task]["models"][key]["verdict"] for task, key in headline_picks(record)
    ]
    total = len(verdicts)
    canvas = Canvas(
        "How a verdict is decided",
        "Written down before the first run. A model is never judged by one lucky month or one "
        "lucky seed.",
    )
    steps = (
        ("Pick the reference", ("the best classical model", "on validation data")),
        ("Score the test months", ("squared error per month,", "averaged over 3 seeds")),
        ("Take the difference", ("model error minus", "reference error")),
        ("Block bootstrap", ("12-month blocks, 5,000", "resamples, family-wise 95%")),
    )
    for i, (title, lines) in enumerate(steps):
        x = 64.0 + i * 464
        node(canvas, x, 190, 408, 170, title, lines, title_size=26, line_size=22)
        if i:
            connector(canvas, (x - 56, 275), (x - 4, 275))

    connector(canvas, (1660, 360), (1660, 420), (1560, 420), (1560, 450))
    diamond(canvas, 1560, 560, 520, 220, "Whole interval", "below zero?")
    connector(canvas, (1300, 560), (1224, 560))
    canvas.text(1262, 542, "no", size=22, bold=True, align="center")
    diamond(canvas, 960, 560, 520, 220, "Whole interval", "above zero?")
    connector(canvas, (700, 560), (360, 560), (360, 746))
    canvas.text(530, 542, "no", size=22, bold=True, align="center")
    connector(canvas, (1560, 670), (1560, 746))
    canvas.text(1584, 716, "yes", size=22, bold=True)
    connector(canvas, (960, 670), (960, 746))
    canvas.text(984, 716, "yes", size=22, bold=True)

    for cx, title, verdict, fill, ink in (
        (1560, "BETTER", "better", LIGHT.good, "#ffffff"),
        (960, "WORSE", "worse", LIGHT.critical, "#ffffff"),
        (360, "NO DETECTABLE DIFFERENCE", "no detectable difference", "#eeede8", LIGHT.ink),
    ):
        node(
            canvas,
            cx - 250,
            750,
            500,
            170,
            title,
            (f"{verdicts.count(verdict)} of {total} comparisons",),
            fill=fill,
            ink=ink,
            title_size=28,
            line_size=30,
        )
    canvas.text(
        64,
        976,
        f"Pre-registered run: {total} comparisons, the best deep, quantum and hybrid model of each "
        "of the 4 problems, chosen on validation data.",
        size=22,
        color=LIGHT.ink2,
    )
    canvas.text(
        64,
        1016,
        '"No detectable difference" does not mean "equally good": the test months may be too few '
        "to tell.",
        size=22,
        color=LIGHT.ink2,
    )
    canvas.save(out / "03_flow_decision_rule.png")


def figure_validation(files: dict[str, Any], out: Path) -> None:
    record, data, reproduce = files["record"], files["data"], files["reproduce"]
    controls = files["controls"]
    checks = {c["check"]: c for c in data["checks"]}
    statuses = [c["status"] for c in data["checks"]]
    bls = checks["CPI index agrees with the BLS API (series CUSR0000SA0)"]
    nber = checks["recession dates equal NBER's published table"]
    spx = checks["S&P 500 closes move with the independent French market factor"]
    french = checks["market-return verdicts on today's revised factors"]
    tasks = reproduce["tasks"].values()
    cross = [v for t in tasks for v in t["cross_implementation"].values()]
    leakage = [ok for t in tasks for ok in t["leakage"].values()]
    loss_gap = max(t["largest_relative_loss_gap_against_record"] for t in tasks)
    models = record["tasks"]["recession"]["models"]
    placebo = controls["placebo"]
    found = sum(
        any(v["verdict"] == "better" for v in case["models"].values())
        for case in controls["positive"].values()
    )
    matrix = verdict_matrix(files)
    cells = [
        verdict
        for by_model in matrix.values()
        for key, by_analysis in by_model.items()
        if models[key]["family"] in ADVANCED
        for verdict in by_analysis.values()
    ]
    canvas = Canvas(
        "How the numbers were checked",
        "Five checks run after the first result. They test that result; they do not change the "
        "rule.",
    )
    cards = (
        (
            "Real data",
            (
                f"{statuses.count('pass')} of {len(statuses)} data checks",
                f"pass, {statuses.count('note')} noted, {statuses.count('FAIL')} fail",
                "",
                f"CPI vs BLS: within {100 * bls['largest_relative_gap']:.3f}%",
                f"NBER recessions: {nber['recessions']}",
                f"S&P vs French: r = {spx['correlation']:.3f}",
                "French data revised:",
                f"{len(french['changed'])} verdicts change",
            ),
        ),
        (
            "Recomputed",
            (
                "Losses rebuilt from",
                "saved predictions:",
                f"gap {loss_gap:.0e}",
                "",
                f"{len(cross)} model-problem pairs",
                "rebuilt with other code",
                "(scikit-learn, NumPy,",
                f"PennyLane): gap {max(v['largest_gap'] for v in cross):.0e}",
            ),
        ),
        (
            "No leakage",
            (
                f"{sum(leakage)} of {len(leakage)} tests pass",
                "",
                "Replacing test targets",
                "changes no prediction",
                "",
                "Replacing future inputs",
                "changes no choice",
            ),
        ),
        (
            "Able to see a win?",
            (
                "Synthetic problems with",
                "a real advantage:",
                f"found in {found} of {len(controls['positive'])}",
                "",
                "Pure noise:",
                f'{placebo["false_better"]} false "better" in',
                f"{placebo['comparisons']} comparisons",
            ),
        ),
        (
            "Second opinions",
            (
                "Blocks of 3 to 24 months",
                "Diebold-Mariano + Holm",
                "Model Confidence Set",
                "10 seeds instead of 3",
                "Refit every year",
                "",
                f'"better": {cells.count("better")} of {len(cells)}',
            ),
        ),
    )
    for i, (title, lines) in enumerate(cards):
        x = 64.0 + i * 366
        node(canvas, x, 196, 328, 500, "", ())
        canvas.dot(x + 164, 250, LIGHT.accent, 27)
        canvas.text(x + 164, 260, str(i + 1), size=28, color="#ffffff", bold=True, align="center")
        canvas.text(x + 164, 326, title, size=26, bold=True, align="center")
        y = 378.0
        for line in lines:
            canvas.text(x + 164, y, line, size=21, color=LIGHT.ink2, align="center")
            y += 37
        if i:
            connector(canvas, (x - 38, 446), (x - 3, 446))
        connector(canvas, (x + 164, 696), (x + 164, 730), head=False)
    connector(canvas, (228, 730), (1692, 730), head=False)
    connector(canvas, (960, 730), (960, 782))
    matrix_picks = headline_picks(record)
    worse = [
        sum(matrix[t][k][a] == "worse" for t, k in matrix_picks)
        for a in next(iter(matrix["recession"].values()))
    ]
    exploratory = "Exploratory study on historical data. Nothing about larger models or hardware."
    title = "No deep, quantum or hybrid model was detectably better than the best classical model"
    lines = [
        f"0 better under every analysis; the number found worse ranges from {min(worse)} to "
        f"{max(worse)} of {len(matrix_picks)}, so quote that with care.",
        exploratory,
    ]
    for item in exceptions(files)[:1]:
        label = models[item["model"]]["label"]
        title = "Pre-registered run: no deep, quantum or hybrid model beat the best classical one"
        lines = [
            f"Later analyses: {cells.count('better')} of {len(cells)} came out better, {label} on "
            f"{TITLES[item['task']].split(',')[0].lower()} with {item['analysis']},",
            "against a reference that weakened; against the strongest classical model: "
            f"{item.get('strongest_verdict', 'not compared')}.",
            exploratory,
        ]
    node(
        canvas,
        264,
        786,
        1392,
        210,
        title,
        lines,
        accent=LIGHT.accent,
        title_size=30,
        line_size=23,
    )
    canvas.save(out / "04_flow_validation.png")
