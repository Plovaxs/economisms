"""Every figure of the second arena, drawn from the files in `docs/arena_v2/results/` and from the
model definitions themselves. Nothing is typed by hand.

`python -m prometheus.arena.v2.figures` writes `docs/arena_v2/figures/`.
"""

from __future__ import annotations

import json
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

from prometheus.arena.v2 import circuits, models, problems, study

RESULTS = study.OUTPUT / "results"
FIGURES = study.OUTPUT / "figures"
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
# the desktop app's validated categorical order, one fixed slot a family
COLOURS = {
    "econometric": "#2a78d6",
    "deep": "#eb6834",
    "quantum": "#1baf7a",
    "hybrid": "#eda100",
    "compressed": "#e87ba4",
    "ml": "#6250d6",
    "basic": MUTED,
}
FAMILY_NAMES = {
    "basic": "Basic rule",
    "econometric": "Econometric",
    "ml": "Classical ML",
    "deep": "Deep learning",
    "hybrid": "Hybrid",
    "quantum": "Quantum only",
    "compressed": "Classical on 4 components",
}
TITLES = {
    "n1_inflation": "N1 · Inflation, 18 countries",
    "n2_volatility": "N2 · Realised volatility, 15 portfolios",
    "n3_return": "N3 · Excess return, 15 portfolios",
    "e_recession": "E · US recession (exploratory)",
    "e_inflation": "E · US inflation (exploratory)",
    "e_volatility": "E · S&P 500 volatility (exploratory)",
    "e_market_return": "E · US market return (exploratory)",
}


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK2,
            "axes.titlecolor": INK,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "font.size": 9,
            "legend.frameon": False,
            "lines.linewidth": 1.6,
        }
    )


def _read(name: str) -> Any:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def _save(figure: Figure, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(figure)


def _all_models() -> dict[str, dict[str, Any]]:
    """problem -> model or arm -> measures."""
    out: dict[str, dict[str, Any]] = {}
    for name in (
        "classical_results.json",
        "deep_learning_results.json",
        "hybrid_results.json",
        "quantum_results.json",
    ):
        for problem, block in _read(name).items():
            out.setdefault(problem, {}).update(block["models"])
    return out


def _family(key: str) -> str:
    return models.family(key.split(":")[0])


def _colour(key: str) -> str:
    return COLOURS[_family(key)]


def _pretty(key: str) -> str:
    return "its classical-layer twin" if key.endswith(":classical") else key


def losses_by_model(problem: str, table: dict[str, Any], champions: dict[str, Any]) -> None:
    keys = sorted((k for k in table if ":" not in k), key=lambda k: table[k]["test_loss"])
    values = [table[k]["test_loss"] for k in keys]
    figure, axes = plt.subplots(figsize=(8.0, 0.19 * len(keys) + 1.4))
    positions = np.arange(len(keys))
    axes.barh(positions, values, height=0.72, color=[COLOURS[_family(k)] for k in keys])
    marks = {champions["C"]: " · C", champions["D"]: " · D", champions["H"]: " · H"}
    axes.set_yticks(positions, [k + marks.get(k, "") for k in keys], fontsize=7)
    for label, key in zip(axes.get_yticklabels(), keys, strict=True):
        if key in marks:
            label.set_fontweight("bold")
    axes.invert_yaxis()
    basic = min((k for k in keys if _family(k) == "basic"), key=lambda k: table[k]["test_loss"])
    axes.axvline(table[basic]["test_loss"], color=INK2, linewidth=1.0, linestyle=(0, (4, 3)))
    low = min(values)
    high = float(np.quantile(values, 0.9))
    axes.set_xlim(low * 0.9, max(high, table[basic]["test_loss"]) * 1.12)
    for position, value in zip(positions, values, strict=True):
        beyond = value > axes.get_xlim()[1]
        axes.text(
            min(value, axes.get_xlim()[1] * 0.995),
            float(position),
            f" {value:.3f}" + (" ▸" if beyond else ""),
            va="center",
            ha="right" if beyond else "left",
            fontsize=6,
            color=INK,
        )
    axes.set_xlabel("test loss (lower is better) · dashed line: best basic rule")
    axes.set_title(TITLES[problem], loc="left")
    used = list(dict.fromkeys(_family(k) for k in keys))
    handles = [Rectangle((0, 0), 1, 1, color=COLOURS[f]) for f in used]
    axes.legend(
        handles,
        [FAMILY_NAMES[f] for f in used],
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        fontsize=7,
    )
    axes.grid(axis="x")
    _save(figure, f"losses_{problem}")


def hypotheses_forest(comparisons: dict[str, Any]) -> None:
    rows = comparisons["hypotheses"]
    figure, axes = plt.subplots(figsize=(8.0, 3.4))
    for position, (name, r) in enumerate(rows.items()):
        reference = r["difference"] / r["relative_difference"] if r["relative_difference"] else 1.0
        centre = 100.0 * r["relative_difference"]
        low, high = (
            100.0 * r["interval95_low"] / reference,
            100.0 * r["interval95_high"] / reference,
        )
        colour = COLOURS["deep"] if name in ("H1", "H2", "H3") else COLOURS["hybrid"]
        axes.plot([low, high], [position, position], color=colour, linewidth=2.0)
        axes.plot(centre, position, "o", color=colour, markersize=8)
        axes.annotate(
            f"{centre:+.1f}% · {r['decision']}",
            (high, position),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=INK,
        )
    axes.axvspan(-2.0, 2.0, color=GRID, alpha=0.6, zorder=0)
    axes.axvline(0.0, color=INK2, linewidth=1.0)
    axes.set_yticks(
        range(len(rows)),
        [
            f"{n}  {r['problem'].split('_')[0].upper()} · {r['model']} vs {_pretty(r['against'])}"
            for n, r in rows.items()
        ],
    )
    axes.invert_yaxis()
    axes.set_xlabel(
        "loss difference, % of the reference (negative: first model better); 95% interval; "
        "band: ±2%"
    )
    axes.set_title("The six pre-specified comparisons", loc="left")
    axes.margins(x=0.18)
    _save(figure, "hypotheses")


def forecasts(problem_name: str, champions: dict[str, Any]) -> None:
    """The month's average over the panel's series: actual against C and D."""
    with np.load(RESULTS / "predictions" / f"{problem_name}.npz") as stored:
        months = stored["month"].astype("datetime64[M]")
        target = stored["target"]
        chosen = {role: stored[f"{champions[role]}|B"].mean(axis=0) for role in ("C", "D")}
    stamps = np.unique(months)

    def average(values: np.ndarray) -> np.ndarray:
        return np.array([values[months == m].mean() for m in stamps])

    figure, axes = plt.subplots(figsize=(9.0, 3.0))
    axes.plot(stamps, average(target), color=INK, linewidth=1.2, label="actual")
    for role in ("C", "D"):
        axes.plot(
            stamps,
            average(chosen[role]),
            color=_colour(champions[role]),
            label=f"{role}: {champions[role]}",
        )
    axes.set_title(f"{TITLES[problem_name]} · average of the series", loc="left")
    axes.legend(ncols=3, loc="upper left", fontsize=8)
    axes.grid(axis="y")
    _save(figure, f"forecast_{problem_name}")


def error_distributions(problem_name: str, champions: dict[str, Any]) -> None:
    with np.load(RESULTS / "predictions" / f"{problem_name}.npz") as stored:
        target, scale = stored["target"], stored["scale"]
        errors = {
            role: ((target - stored[f"{champions[role]}|B"]) / scale).ravel()
            for role in ("C", "D", "H")
        }
    figure, axes = plt.subplots(figsize=(6.0, 3.0))
    bins = np.linspace(-3.0, 3.0, 61).tolist()
    for role in ("C", "D", "H"):
        axes.hist(
            np.clip(errors[role], -3.0, 3.0),
            bins=bins,
            density=True,
            histtype="step",
            linewidth=1.5,
            color=_colour(champions[role]),
            label=f"{role}: {champions[role]}",
        )
    axes.set_title(f"{TITLES[problem_name]} · errors", loc="left")
    axes.set_xlabel("error / training standard deviation (tails beyond ±3 piled at the ends)")
    axes.legend(fontsize=8)
    _save(figure, f"errors_{problem_name}")


def learning_curves(champions: dict[str, Any]) -> None:
    figure, grid = plt.subplots(2, 3, figsize=(10.0, 5.2), sharex=False)
    for column, problem in enumerate(problems.PANELS):
        for row, role in enumerate(("D", "H")):
            key = champions[problem][role]
            report = json.loads(
                (study.WORK / "evaluation" / f"{problem}__{key}.json").read_text("utf-8")
            )
            history = report["runs"][f"{key}|B|0"]["history"]
            epochs = [h["epoch"] for h in history]
            axes: Axes = grid[row][column]
            axes.plot(epochs, [h["train_loss"] for h in history], color=MUTED, label="training")
            axes.plot(
                epochs,
                [h["validation_loss"] for h in history],
                color=COLOURS["deep" if role == "D" else "hybrid"],
                label="validation",
            )
            axes.set_title(f"{problem.split('_')[0].upper()} · {role}: {key}", fontsize=9)
            axes.grid(axis="y")
            if column == 0:
                axes.set_ylabel("loss")
            if row == 1:
                axes.set_xlabel("epoch")
    grid[0][0].legend(fontsize=8)
    figure.suptitle("Training of the chosen deep and hybrid models (seed 0)", color=INK)
    figure.tight_layout()
    _save(figure, "learning_curves")


def search_histories() -> None:
    figure, grid = plt.subplots(1, 3, figsize=(10.0, 3.2))
    for axes, problem in zip(grid, problems.PANELS, strict=True):
        ceiling = []
        for name in models.searched_models(problems.development(problems.build(problem))):
            selection = study.read_selection(problem, name)
            values = [t.get("validation_loss", np.inf) for t in selection["trials"]]
            best = np.minimum.accumulate(values)
            family = models.family(name)
            axes.plot(
                np.arange(1, len(best) + 1),
                best,
                color=COLOURS[family],
                alpha=0.55,
                linewidth=0.9,
            )
            ceiling.append(best[-1])
        axes.set_ylim(min(ceiling) * 0.97, float(np.quantile(ceiling, 0.85)) * 1.25)
        axes.axvline(study.TRIALS_A + 0.5, color=INK2, linewidth=0.8, linestyle=(0, (3, 3)))
        axes.xaxis.set_major_locator(MaxNLocator(integer=True))
        axes.set_title(problem.split("_")[0].upper() + " · best so far", fontsize=9)
        axes.set_xlabel("trial (dashed: end of track A)")
        axes.grid(axis="y")
    grid[0].set_ylabel("validation loss")
    used = ("ml", "deep", "hybrid", "quantum", "compressed")
    handles = [Line2D([], [], color=COLOURS[f]) for f in used]
    figure.legend(
        handles,
        [FAMILY_NAMES[f] for f in used],
        loc="lower center",
        ncols=5,
        fontsize=8,
        bbox_to_anchor=(0.5, -0.06),
    )
    figure.tight_layout()
    _save(figure, "search_histories")


def ablation_figure(ablation: dict[str, Any]) -> None:
    arms = ("trainable", "frozen", "classical", "no_circuit", "no_bottleneck")
    markers = ("o", "s", "D", "^", "v")
    colours = (COLOURS["hybrid"], COLOURS["quantum"], COLOURS["econometric"], MUTED, INK2)
    figure, grid = plt.subplots(1, 3, figsize=(10.0, 3.0), sharey=True)
    for axes, problem in zip(grid, problems.PANELS, strict=True):
        table = ablation[problem]["hybrid"]["losses"]
        for position, (_, losses) in enumerate(table.items()):
            styles = zip(arms, markers, colours, strict=True)
            for offset, (arm, marker, colour) in enumerate(styles):
                # each arm on its own line, so that equal losses do not hide one another
                axes.plot(
                    losses[arm],
                    position + 0.13 * (offset - 2),
                    marker,
                    color=colour,
                    markersize=6,
                    label=arm if position == 0 else None,
                )
        axes.set_yticks(range(len(table)), list(table))
        axes.set_title(problem.split("_")[0].upper(), fontsize=10)
        axes.set_xlabel("test loss")
        axes.grid(axis="x")
    grid[0].invert_yaxis()
    handles, labels = grid[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncols=5, bbox_to_anchor=(0.5, -0.07))
    figure.suptitle("What stands in the circuit's place (track B)", color=INK)
    figure.tight_layout()
    _save(figure, "ablations")


def pareto(
    problem: str, table: dict[str, Any], cost: dict[str, Any], champions: dict[str, Any]
) -> None:
    figure, axes = plt.subplots(figsize=(6.4, 4.2))
    points = [
        (max(cost[k]["fit_seconds"], 1e-3), table[k]["test_loss"], k)
        for k in table
        if ":" not in k and k in cost and _family(k) != "basic"
    ]
    for seconds, loss, key in points:
        axes.plot(seconds, loss, "o", color=COLOURS[_family(key)], markersize=6)
    roles = {champions[role]: role for role in ("C", "D", "H")}
    best = np.inf
    for seconds, loss, key in sorted(points):
        frontier = loss < best
        best = min(best, loss)
        if frontier or key in roles:
            axes.annotate(
                f"{roles[key]}: {key}" if key in roles else key,
                (seconds, loss),
                xytext=(3, -9),
                textcoords="offset points",
                fontsize=7,
                fontweight="bold" if key in roles else "normal",
            )
    values = [p[1] for p in points]
    axes.set_ylim(min(values) * 0.95, float(np.quantile(values, 0.9)) * 1.1)
    axes.set_xscale("log")
    axes.set_xlabel("seconds to fit once (one CPU thread, log scale)")
    axes.set_ylabel("test loss")
    axes.set_title(f"{TITLES[problem]} · loss and cost", loc="left")
    used = list(dict.fromkeys(_family(k) for _, _, k in points))
    handles = [Line2D([], [], marker="o", linestyle="", color=COLOURS[f]) for f in used]
    axes.legend(handles, [FAMILY_NAMES[f] for f in used], fontsize=7)
    axes.grid(True)
    _save(figure, f"pareto_{problem}")


def recession_figures(scores: dict[str, Any], champions: dict[str, Any]) -> None:
    from sklearn.metrics import precision_recall_curve, roc_curve

    chosen = [champions["C"], champions["D"], champions["H"]]
    colours = [_colour(key) for key in chosen]
    with np.load(RESULTS / "predictions" / "e_recession.npz") as stored:
        label = stored["target"].astype(int)
        probability = {k: stored[f"{k}|B"].mean(axis=0) for k in chosen}
    figure, (roc, pr, calibration) = plt.subplots(1, 3, figsize=(10.0, 3.2))
    for key, colour, role in zip(chosen, colours, ("C", "D", "H"), strict=True):
        false_rate, true_rate, _ = roc_curve(label, probability[key])
        roc.plot(false_rate, true_rate, color=colour, label=f"{role}: {key}")
        precision, recall, _ = precision_recall_curve(label, probability[key])
        pr.plot(recall, precision, color=colour)
        bins = scores["models"][key]["calibration"]
        calibration.plot(
            [b["forecast"] for b in bins], [b["observed"] for b in bins], "o-", color=colour
        )
    roc.plot([0, 1], [0, 1], color=MUTED, linewidth=0.8)
    pr.axhline(label.mean(), color=MUTED, linewidth=0.8)
    calibration.plot([0, 1], [0, 1], color=MUTED, linewidth=0.8)
    for axes, title in ((roc, "ROC"), (pr, "Precision and recall"), (calibration, "Calibration")):
        axes.set_title(title, fontsize=10)
        axes.grid(True)
    roc.legend(fontsize=7)
    figure.suptitle(
        f"US recession, test months (prevalence {label.mean():.0%}, seed-averaged)", color=INK
    )
    figure.tight_layout()
    _save(figure, "recession_curves")

    figure, grid = plt.subplots(1, 3, figsize=(8.0, 2.8))
    for axes, key, role in zip(grid, chosen, ("C", "D", "H"), strict=True):
        m = scores["models"][key]["ensemble"]
        matrix = np.array(
            [
                [m["true_negatives"], m["false_alarms"]],
                [m["misses"], m["true_positives"]],
            ]
        )
        axes.imshow(matrix, cmap="Blues")
        for (i, j), value in np.ndenumerate(matrix):
            dark = value > matrix.max() / 2
            axes.text(
                j,
                i,
                f"{value:.0f}",
                ha="center",
                va="center",
                color="white" if dark else INK,
                fontsize=11,
            )
        axes.set_xticks([0, 1], ["calm", "recession"], fontsize=8)
        axes.set_yticks([0, 1], ["calm", "recession"], fontsize=8)
        axes.set_xlabel("forecast", fontsize=8)
        axes.set_title(f"{role}: {key}", fontsize=9)
    grid[0].set_ylabel("actual", fontsize=8)
    figure.suptitle("Confusion matrices at the threshold fixed on validation", color=INK)
    figure.tight_layout()
    _save(figure, "recession_confusion")


def size_figure() -> None:
    result = _read("size_experiment.json")
    figure, axes = plt.subplots(figsize=(6.0, 3.4))
    for name in result["models"]:
        curve = result["test_loss"][name]
        axes.plot(
            result["sizes"],
            [curve[str(n)]["loss"] for n in result["sizes"]],
            "o-",
            color=COLOURS[_family(name)],
            label=name,
        )
    axes.set_xticks(result["sizes"])
    axes.set_xlabel("countries the model learns from")
    axes.set_ylabel("test loss on the country it is scored on")
    axes.set_title("N1 · does more data help?", loc="left")
    axes.legend(fontsize=8)
    axes.grid(axis="y")
    _save(figure, "size_experiment")


def first_arena_training() -> None:
    audit = _read("v1_training_audit.json")
    figure, grid = plt.subplots(1, 3, figsize=(10.0, 3.0))
    for axes, (task, key) in zip(
        grid, (("inflation", "gru"), ("inflation", "hybrid_gru"), ("recession", "mlp")), strict=True
    ):
        for label, colour, name in (
            ("full_batch", MUTED, "one update an epoch (first arena)"),
            ("mini_batch", COLOURS["deep"], "mini-batches of 64"),
        ):
            run = audit[task][key][label]
            curve = run["validation_curve"]
            steps = run["steps_run"] / len(curve)
            x = np.arange(1, len(curve) + 1) * steps
            axes.plot(x, curve, color=colour, label=name)
            axes.plot(run["best_step"], run["validation_loss"], "o", color=colour)
        axes.set_xscale("log")
        axes.set_title(f"{task} · {key}", fontsize=9)
        axes.set_xlabel("weight updates (log scale); dot: kept")
        axes.grid(axis="y")
    grid[0].set_ylabel("validation loss")
    grid[0].legend(fontsize=7)
    figure.tight_layout()
    _save(figure, "first_arena_training")


def circuit_figure() -> None:
    """The circuit as PennyLane draws it, from the same entangling pairs the simulator uses."""
    import pennylane as qml

    n, depth = 4, 2
    device = qml.device("default.qubit", wires=n)

    @qml.qnode(device)  # type: ignore[untyped-decorator]
    def run() -> list[Any]:
        for wire in range(n):
            qml.RX(0.1, wires=wire)
        for layer in range(depth):
            for wire in range(n):
                qml.Rot(0.1, 0.2, 0.3, wires=wire)
            for control, target in circuits.cnot_pairs(n, "ring", layer):
                qml.CNOT(wires=[control, target])
        return [qml.expval(qml.PauliZ(w)) for w in range(n)]

    figure, axes = qml.draw_mpl(run, show_all_wires=True, decimals=None)()
    axes.set_title("The circuit: 4 qubits, 2 layers, ring entanglement", fontsize=14)
    _save(figure, "circuit")


def main() -> None:
    _style()
    champions = json.loads(study.CHAMPIONS.read_text(encoding="utf-8"))
    table = _all_models()
    cost = _read("computational_costs.json")
    for problem in table:
        losses_by_model(problem, table[problem], champions[problem])
        pareto(problem, table[problem], cost[problem], champions[problem])
    for problem in problems.PANELS:
        forecasts(problem, champions[problem])
        error_distributions(problem, champions[problem])
    comparisons = _read("statistical_comparisons.json")
    hypotheses_forest(comparisons)
    ablation_figure(_read("ablation_results.json"))
    learning_curves(champions)
    search_histories()
    recession_figures(_read("classification_metrics.json"), champions["e_recession"])
    if (RESULTS / "size_experiment.json").is_file():
        size_figure()
    first_arena_training()
    circuit_figure()
    print("written", FIGURES, flush=True)


if __name__ == "__main__":
    main()
