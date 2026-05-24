"""
Test 1 + Test 5 plots.

Reads the CSVs produced by metrics.py and renders thesis-ready figures:

  Test 1
    fig_confusion_matrix.png       2x2 heatmap (sklearn-style)
    fig_accuracy_by_domain.png     bar chart of accuracy per domain
    fig_accuracy_by_difficulty.png bar chart (clear vs borderline)
    fig_f1_breakdown.png           grouped bars of F1_A / F1_B / macro-F1

  Test 5
    fig_faithfulness.png           bar chart of all faithfulness checks

  Combined
    fig_overview.png               2x2 summary figure (one figure for the
                                   thesis "evaluation summary" slot)

Pure local computation - no LLM calls, no network.

Usage:
    C:\Python313\python.exe evaluation/plots.py
"""

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")          # headless-safe
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PLOTS_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PLOTS_DIR / "results"
FIGURES_DIR = PLOTS_DIR / "figures"

TEST1_CSV = RESULTS_DIR / "test1_metrics.csv"
TEST5_CSV = RESULTS_DIR / "test5_metrics.csv"


# ---------------------------------------------------------------------------
# CSV loading
# ---------------------------------------------------------------------------

def load_test1() -> dict:
    """Returns {slice_name: {col: value}} with numerics coerced to float/int."""
    if not TEST1_CSV.exists():
        raise FileNotFoundError(f"Missing {TEST1_CSV}. Run metrics.py first.")
    out = {}
    with open(TEST1_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            parsed = {}
            for k, v in row.items():
                if k == "slice":
                    parsed[k] = v
                else:
                    try:
                        parsed[k] = float(v)
                    except (ValueError, TypeError):
                        parsed[k] = v
            out[row["slice"]] = parsed
    return out


def load_test5() -> list:
    if not TEST5_CSV.exists():
        raise FileNotFoundError(f"Missing {TEST5_CSV}. Run metrics.py first.")
    rows = []
    with open(TEST5_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                row["rate_pct"] = float(row["rate_pct"]) if row["rate_pct"] else None
            except ValueError:
                row["rate_pct"] = None
            rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

CORRECT_COLOR = "#2a9d8f"
WRONG_COLOR = "#e76f51"
NEUTRAL_COLOR = "#4a7ab8"
ACCENT_COLOR = "#f4a261"


def _annotate_bars(ax, rects, fmt="{:.1f}%", offset=1.2):
    for r in rects:
        h = r.get_height()
        if h is None or np.isnan(h):
            continue
        ax.text(r.get_x() + r.get_width() / 2, h + offset, fmt.format(h),
                ha="center", va="bottom", fontsize=9)


# ---------------------------------------------------------------------------
# Test 1 — Confusion matrix
# ---------------------------------------------------------------------------

def plot_confusion_matrix(test1: dict, save_to: Path) -> None:
    overall = test1.get("overall")
    if not overall:
        return
    cm = np.array([
        [int(overall["tp_a"]), int(overall["fn_a"])],
        [int(overall["fp_a"]), int(overall["tn_a"])],
    ])
    labels = ["OPTION_A", "OPTION_B"]

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cm, cmap="Blues", vmin=0)

    ax.set_xticks(range(2))
    ax.set_yticks(range(2))
    ax.set_xticklabels([f"Pred\n{l}" for l in labels])
    ax.set_yticklabels([f"Expected\n{l}" for l in labels])
    ax.set_title(f"Confusion Matrix  (n = {int(overall['n'])}, acc = {overall['accuracy']:.1f}%)")

    threshold = cm.max() / 2 if cm.max() > 0 else 0
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > threshold else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color=color, fontsize=18, fontweight="bold")

    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.savefig(save_to)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Test 1 — Accuracy by domain
# ---------------------------------------------------------------------------

def plot_accuracy_by_domain(test1: dict, save_to: Path) -> None:
    domain_rows = sorted(
        [(k.replace("domain__", ""), v) for k, v in test1.items() if k.startswith("domain__")],
        key=lambda kv: kv[0],
    )
    if not domain_rows:
        return

    domains = [k for k, _ in domain_rows]
    accs = [v["accuracy"] for _, v in domain_rows]
    counts = [int(v["n"]) for _, v in domain_rows]
    overall = test1.get("overall", {})
    overall_acc = overall.get("accuracy")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    rects = ax.bar(domains, accs, color=NEUTRAL_COLOR, edgecolor="black", linewidth=0.5)
    _annotate_bars(ax, rects)
    if overall_acc is not None:
        ax.axhline(overall_acc, color=ACCENT_COLOR, linestyle="--", linewidth=1.5,
                   label=f"Overall: {overall_acc:.1f}%")
        ax.legend(loc="lower right")
    ax.set_ylim(0, 110)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy by Domain")
    ax.set_xticks(range(len(domains)))
    ax.set_xticklabels([f"{d}\n(n={n})" for d, n in zip(domains, counts)])
    fig.savefig(save_to)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Test 1 — Accuracy by difficulty
# ---------------------------------------------------------------------------

def plot_accuracy_by_difficulty(test1: dict, save_to: Path) -> None:
    diff_rows = [(k.replace("difficulty__", ""), v)
                 for k, v in test1.items() if k.startswith("difficulty__")]
    diff_rows.sort(key=lambda kv: 0 if kv[0] == "clear" else 1)
    if not diff_rows:
        return

    diffs = [k for k, _ in diff_rows]
    accs = [v["accuracy"] for _, v in diff_rows]
    counts = [int(v["n"]) for _, v in diff_rows]

    fig, ax = plt.subplots(figsize=(5, 4.5))
    rects = ax.bar(diffs, accs,
                   color=[CORRECT_COLOR if d == "clear" else ACCENT_COLOR for d in diffs],
                   edgecolor="black", linewidth=0.5)
    _annotate_bars(ax, rects)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy by Difficulty")
    ax.set_xticks(range(len(diffs)))
    ax.set_xticklabels([f"{d}\n(n={n})" for d, n in zip(diffs, counts)])
    fig.savefig(save_to)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Test 1 — F1 breakdown
# ---------------------------------------------------------------------------

def plot_f1_breakdown(test1: dict, save_to: Path) -> None:
    overall = test1.get("overall")
    if not overall:
        return
    labels = ["F1_A", "F1_B", "Macro-F1"]
    values = [overall["f1_a"], overall["f1_b"], overall["macro_f1"]]
    colors = [NEUTRAL_COLOR, ACCENT_COLOR, CORRECT_COLOR]

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    rects = ax.bar(labels, values, color=colors, edgecolor="black", linewidth=0.5)
    _annotate_bars(ax, rects)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Score (%)")
    ax.set_title(f"F1 Breakdown  (n = {int(overall['n'])})")
    fig.savefig(save_to)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Test 5 — Faithfulness
# ---------------------------------------------------------------------------

def plot_faithfulness(test5_rows: list, save_to: Path) -> None:
    if not test5_rows:
        return

    display_labels = {
        "argument_grounding": "Argument\ngrounding",
        "opposing_claim_grounding": "Opposing-claim\ngrounding",
        "justification_grounding_lenient": "Justification\n(lenient)",
        "justification_grounding_strict": "Justification\n(strict)",
        "extraction_criterion_match": "Criterion\nmatch",
        "extraction_fact_recall_a": "Fact recall\n(A)",
        "extraction_fact_recall_b": "Fact recall\n(B)",
        "relevance_score_sanity": "Relevance score\nsanity",
    }
    order = list(display_labels.keys())

    by_check = {r["check"]: r for r in test5_rows}
    labels, values = [], []
    for k in order:
        if k in by_check and by_check[k]["rate_pct"] is not None:
            labels.append(display_labels[k])
            values.append(by_check[k]["rate_pct"])

    if not values:
        return

    def _color(v):
        if v >= 90:
            return CORRECT_COLOR
        if v >= 70:
            return NEUTRAL_COLOR
        if v >= 50:
            return ACCENT_COLOR
        return WRONG_COLOR

    fig, ax = plt.subplots(figsize=(11, 4.8))
    rects = ax.bar(labels, values, color=[_color(v) for v in values],
                   edgecolor="black", linewidth=0.5)
    _annotate_bars(ax, rects)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Score (%)")
    ax.set_title("Test 5 - Faithfulness Checks")
    ax.tick_params(axis="x", labelsize=9)
    fig.savefig(save_to)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Overview — 2x2 summary figure
# ---------------------------------------------------------------------------

def plot_overview(test1: dict, test5_rows: list, save_to: Path) -> None:
    overall = test1.get("overall")
    if not overall:
        return

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # ----- (0,0) Confusion matrix -----
    ax = axes[0, 0]
    cm = np.array([
        [int(overall["tp_a"]), int(overall["fn_a"])],
        [int(overall["fp_a"]), int(overall["tn_a"])],
    ])
    im = ax.imshow(cm, cmap="Blues", vmin=0)
    labels = ["OPTION_A", "OPTION_B"]
    ax.set_xticks(range(2)); ax.set_yticks(range(2))
    ax.set_xticklabels([f"Pred {l}" for l in labels])
    ax.set_yticklabels([f"Exp {l}" for l in labels])
    threshold = cm.max() / 2 if cm.max() > 0 else 0
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > threshold else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color=color, fontsize=16, fontweight="bold")
    ax.set_title(f"Confusion Matrix (acc = {overall['accuracy']:.1f}%)")
    ax.grid(False)

    # ----- (0,1) F1 breakdown -----
    ax = axes[0, 1]
    f1_labels = ["F1_A", "F1_B", "Macro-F1"]
    f1_values = [overall["f1_a"], overall["f1_b"], overall["macro_f1"]]
    rects = ax.bar(f1_labels, f1_values, color=[NEUTRAL_COLOR, ACCENT_COLOR, CORRECT_COLOR],
                   edgecolor="black", linewidth=0.5)
    _annotate_bars(ax, rects)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Score (%)")
    ax.set_title("F1 Breakdown")

    # ----- (1,0) Accuracy by domain -----
    ax = axes[1, 0]
    domain_rows = sorted(
        [(k.replace("domain__", ""), v) for k, v in test1.items() if k.startswith("domain__")],
        key=lambda kv: kv[0],
    )
    if domain_rows:
        domains = [k for k, _ in domain_rows]
        accs = [v["accuracy"] for _, v in domain_rows]
        counts = [int(v["n"]) for _, v in domain_rows]
        rects = ax.bar(domains, accs, color=NEUTRAL_COLOR, edgecolor="black", linewidth=0.5)
        _annotate_bars(ax, rects)
        ax.axhline(overall["accuracy"], color=ACCENT_COLOR, linestyle="--", linewidth=1.5,
                   label=f"Overall: {overall['accuracy']:.1f}%")
        ax.legend(loc="lower right")
        ax.set_ylim(0, 110)
        ax.set_ylabel("Accuracy (%)")
        ax.set_title("Accuracy by Domain")
        ax.set_xticks(range(len(domains)))
        ax.set_xticklabels([f"{d}\n(n={n})" for d, n in zip(domains, counts)])
    else:
        ax.set_visible(False)

    # ----- (1,1) Faithfulness -----
    ax = axes[1, 1]
    display_labels = {
        "argument_grounding": "Arg",
        "opposing_claim_grounding": "Opp",
        "justification_grounding_lenient": "Just\n(L)",
        "justification_grounding_strict": "Just\n(S)",
        "extraction_criterion_match": "Crit",
        "extraction_fact_recall_a": "Fact A",
        "extraction_fact_recall_b": "Fact B",
        "relevance_score_sanity": "Sanity",
    }
    order = list(display_labels.keys())
    by_check = {r["check"]: r for r in test5_rows}
    f_labels, f_values = [], []
    for k in order:
        if k in by_check and by_check[k]["rate_pct"] is not None:
            f_labels.append(display_labels[k])
            f_values.append(by_check[k]["rate_pct"])
    if f_values:
        def _color(v):
            if v >= 90: return CORRECT_COLOR
            if v >= 70: return NEUTRAL_COLOR
            if v >= 50: return ACCENT_COLOR
            return WRONG_COLOR
        rects = ax.bar(f_labels, f_values, color=[_color(v) for v in f_values],
                       edgecolor="black", linewidth=0.5)
        _annotate_bars(ax, rects, offset=0.8)
        ax.set_ylim(0, 110)
        ax.set_ylabel("Score (%)")
        ax.set_title("Faithfulness Checks")
        ax.tick_params(axis="x", labelsize=8)
    else:
        ax.set_visible(False)

    fig.suptitle("Evaluation Overview (Test 1 + Test 5)", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_to)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    if not TEST1_CSV.exists() or not TEST5_CSV.exists():
        print(f"Missing CSVs. Run metrics.py first.")
        print(f"  expected: {TEST1_CSV}")
        print(f"  expected: {TEST5_CSV}")
        return 1

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    test1 = load_test1()
    test5 = load_test5()

    figs = {
        "fig_confusion_matrix.png":     lambda p: plot_confusion_matrix(test1, p),
        "fig_accuracy_by_domain.png":   lambda p: plot_accuracy_by_domain(test1, p),
        "fig_accuracy_by_difficulty.png": lambda p: plot_accuracy_by_difficulty(test1, p),
        "fig_f1_breakdown.png":         lambda p: plot_f1_breakdown(test1, p),
        "fig_faithfulness.png":         lambda p: plot_faithfulness(test5, p),
        "fig_overview.png":             lambda p: plot_overview(test1, test5, p),
    }

    print(f"Writing figures to: {FIGURES_DIR.relative_to(PLOTS_DIR.parent)}")
    for name, render in figs.items():
        path = FIGURES_DIR / name
        render(path)
        if path.exists():
            print(f"  + {name}")
        else:
            print(f"  - {name}  (skipped - missing data)")

    return 0


if __name__ == "__main__":
    sys.exit(main())