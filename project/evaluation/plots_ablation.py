"""
Test 4 - Ablation plots.

Reads CSVs from metrics_ablation.py and produces:

  fig_ablation_accuracy.png       accuracy per ablation vs baseline bar chart
  fig_ablation_drop.png           accuracy drop per ablation
  fig_ablation_by_domain.png      accuracy per ablation broken down by domain
  fig_ablation_overview.png       2x2 summary panel

Requires: matplotlib, numpy

Usage:
    C:\Python313\python.exe evaluation/plots_ablation.py
"""

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PLOTS_DIR   = Path(__file__).resolve().parent
RESULTS_DIR = PLOTS_DIR / "results"
FIGURES_DIR = PLOTS_DIR / "figures"

AGG_CSV      = RESULTS_DIR / "test4_metrics.csv"
PER_CASE_CSV = RESULTS_DIR / "test4_per_case.csv"

CORRECT_COLOR = "#2a9d8f"
WRONG_COLOR   = "#e76f51"
NEUTRAL_COLOR = "#4a7ab8"
ACCENT_COLOR  = "#f4a261"
BASELINE_COLOR = "#9b9b9b"

DOMAIN_COLORS = {
    "business":   "#4a7ab8",
    "tech":       "#2a9d8f",
    "hiring":     "#f4a261",
    "operations": "#e76f51",
}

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

# Display order — baseline first, then ablations
ABLATION_ORDER = ["baseline", "extractor", "judge", "advocate_a", "advocate_b", "critic_a", "critic_b"]
DOMAINS = ["business", "tech", "hiring", "operations"]


# ─────────────────────────────────────────────────────────────────────────────
# Loaders
# ─────────────────────────────────────────────────────────────────────────────

def load_aggregate() -> list:
    if not AGG_CSV.exists():
        raise FileNotFoundError(f"Missing {AGG_CSV}. Run metrics_ablation.py first.")
    rows = []
    with open(AGG_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for key in row:
                if key != "ablation":
                    try:
                        row[key] = float(row[key]) if row[key] not in ("", "None") else None
                    except ValueError:
                        pass
            rows.append(row)
    # Sort by ABLATION_ORDER
    order = {a: i for i, a in enumerate(ABLATION_ORDER)}
    rows.sort(key=lambda r: order.get(r["ablation"], 99))
    return rows


def _annotate(ax, rects, fmt="{:.1f}%", offset=1.0):
    for r in rects:
        h = r.get_height()
        if h is None or (isinstance(h, float) and np.isnan(h)):
            continue
        ax.text(r.get_x() + r.get_width() / 2, h + offset, fmt.format(h),
                ha="center", va="bottom", fontsize=8.5)


def _acc_color(ablation: str) -> str:
    if ablation == "baseline":
        return BASELINE_COLOR
    return NEUTRAL_COLOR


def _drop_color(drop) -> str:
    if drop is None:
        return BASELINE_COLOR
    if drop <= 5:
        return CORRECT_COLOR
    if drop <= 15:
        return ACCENT_COLOR
    return WRONG_COLOR


# ─────────────────────────────────────────────────────────────────────────────
# 1. Accuracy bar chart
# ─────────────────────────────────────────────────────────────────────────────

def plot_accuracy(rows: list, save_to: Path) -> None:
    labels = [r["ablation"] for r in rows]
    accs   = [r["accuracy_pct"] if r["accuracy_pct"] is not None else 0.0 for r in rows]
    colors = [_acc_color(r["ablation"]) for r in rows]

    baseline_acc = next((r["accuracy_pct"] for r in rows if r["ablation"] == "baseline"), None)

    fig, ax = plt.subplots(figsize=(9, 5))
    rects = ax.bar(labels, accs, color=colors, edgecolor="black", linewidth=0.5)
    _annotate(ax, rects)
    if baseline_acc is not None:
        ax.axhline(baseline_acc, color="black", linestyle="--", linewidth=1.3,
                   label=f"Baseline: {baseline_acc:.1f}%")
        ax.legend(loc="lower right", fontsize=9)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Test 4 - Accuracy per ablation  (n=40 cases each)")
    ax.tick_params(axis="x", rotation=15)
    fig.savefig(save_to)
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Accuracy drop bar chart
# ─────────────────────────────────────────────────────────────────────────────

def plot_drop(rows: list, save_to: Path) -> None:
    # Exclude baseline row from drop chart
    ablation_rows = [r for r in rows if r["ablation"] != "baseline"]
    if not ablation_rows:
        return

    labels = [r["ablation"] for r in ablation_rows]
    drops  = [r["accuracy_drop"] if r["accuracy_drop"] is not None else 0.0
              for r in ablation_rows]
    colors = [_drop_color(d) for d in drops]

    fig, ax = plt.subplots(figsize=(8, 5))
    rects = ax.bar(labels, drops, color=colors, edgecolor="black", linewidth=0.5)
    _annotate(ax, rects, fmt="{:.1f}%")
    ax.axhline(0, color="black", linewidth=0.8)
    upper = max(drops, default=0) + 10
    lower = min(min(drops, default=0), 0) - 3
    ax.set_ylim(lower, max(upper, 15))
    ax.set_ylabel("Accuracy drop (pp)")
    ax.set_title("Accuracy drop vs full pipeline baseline")
    ax.tick_params(axis="x", rotation=15)

    from matplotlib.patches import Patch
    legend_elems = [
        Patch(facecolor=CORRECT_COLOR, label="≤5pp drop"),
        Patch(facecolor=ACCENT_COLOR,  label="6-15pp drop"),
        Patch(facecolor=WRONG_COLOR,   label=">15pp drop"),
    ]
    ax.legend(handles=legend_elems, loc="upper right", fontsize=9)
    fig.savefig(save_to)
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Accuracy by domain (grouped bars)
# ─────────────────────────────────────────────────────────────────────────────

def plot_by_domain(rows: list, save_to: Path) -> None:
    ablation_labels = [r["ablation"] for r in rows]
    x = np.arange(len(ablation_labels))
    n_domains = len(DOMAINS)
    width = 0.18

    fig, ax = plt.subplots(figsize=(13, 5.5))
    for i, domain in enumerate(DOMAINS):
        col_key = f"{domain}_accuracy_pct"
        vals = [r.get(col_key) if r.get(col_key) is not None else 0.0 for r in rows]
        offset = (i - n_domains / 2 + 0.5) * width
        rects = ax.bar(x + offset, vals, width,
                       label=domain, color=DOMAIN_COLORS[domain],
                       edgecolor="black", linewidth=0.4)

    ax.set_xticks(x)
    ax.set_xticklabels(ablation_labels, rotation=15)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy by domain per ablation  (n=10 cases per domain)")
    ax.legend(loc="lower right", fontsize=9)
    fig.savefig(save_to)
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# 4. 2x2 overview
# ─────────────────────────────────────────────────────────────────────────────

def plot_overview(rows: list, save_to: Path) -> None:
    ablation_rows = [r for r in rows if r["ablation"] != "baseline"]
    baseline_acc = next((r["accuracy_pct"] for r in rows if r["ablation"] == "baseline"), None)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    # ── (0,0) Accuracy all ablations + baseline ──────────────────────────────
    ax = axes[0, 0]
    labels = [r["ablation"] for r in rows]
    accs   = [r["accuracy_pct"] if r["accuracy_pct"] is not None else 0.0 for r in rows]
    colors = [_acc_color(r["ablation"]) for r in rows]
    rects = ax.bar(labels, accs, color=colors, edgecolor="black", linewidth=0.5)
    _annotate(ax, rects)
    if baseline_acc is not None:
        ax.axhline(baseline_acc, color="black", linestyle="--", linewidth=1.2)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy per ablation")
    ax.tick_params(axis="x", rotation=15, labelsize=9)

    # ── (0,1) Accuracy drop ───────────────────────────────────────────────────
    ax = axes[0, 1]
    if ablation_rows:
        drop_labels = [r["ablation"] for r in ablation_rows]
        drops  = [r["accuracy_drop"] if r["accuracy_drop"] is not None else 0.0
                  for r in ablation_rows]
        colors = [_drop_color(d) for d in drops]
        rects = ax.bar(drop_labels, drops, color=colors, edgecolor="black", linewidth=0.5)
        _annotate(ax, rects, fmt="{:.1f}%")
        ax.axhline(0, color="black", linewidth=0.8)
        upper = max(drops, default=0) + 10
        ax.set_ylim(min(min(drops, default=0), 0) - 3, max(upper, 15))
    ax.set_ylabel("Drop (pp)")
    ax.set_title("Accuracy drop vs baseline")
    ax.tick_params(axis="x", rotation=15, labelsize=9)

    # ── (1,0) By domain (baseline + all ablations) ───────────────────────────
    ax = axes[1, 0]
    x = np.arange(len(rows))
    n_domains = len(DOMAINS)
    width = 0.18
    for i, domain in enumerate(DOMAINS):
        col_key = f"{domain}_accuracy_pct"
        vals = [r.get(col_key) if r.get(col_key) is not None else 0.0 for r in rows]
        offset = (i - n_domains / 2 + 0.5) * width
        ax.bar(x + offset, vals, width, label=domain,
               color=DOMAIN_COLORS[domain], edgecolor="black", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([r["ablation"] for r in rows], rotation=15, fontsize=9)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("By domain")
    ax.legend(loc="lower right", fontsize=8)

    # ── (1,1) Clear vs borderline ────────────────────────────────────────────
    ax = axes[1, 1]
    x = np.arange(len(rows))
    width = 0.35
    clear_vals = [r.get("clear_accuracy_pct") if r.get("clear_accuracy_pct") is not None else 0.0
                  for r in rows]
    bord_vals  = [r.get("borderline_accuracy_pct") if r.get("borderline_accuracy_pct") is not None else 0.0
                  for r in rows]
    rects1 = ax.bar(x - width / 2, clear_vals, width, label="clear",
                    color=CORRECT_COLOR, edgecolor="black", linewidth=0.4)
    rects2 = ax.bar(x + width / 2, bord_vals, width, label="borderline",
                    color=ACCENT_COLOR, edgecolor="black", linewidth=0.4)
    _annotate(ax, rects1, offset=0.8)
    _annotate(ax, rects2, offset=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([r["ablation"] for r in rows], rotation=15, fontsize=9)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Clear vs borderline")
    ax.legend(loc="lower right", fontsize=9)

    fig.suptitle("Test 4 - Ablation overview", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_to)
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> int:
    if not AGG_CSV.exists():
        print("Missing test4_metrics.csv. Run metrics_ablation.py first.")
        return 1

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_aggregate()

    figs = {
        "fig_ablation_accuracy.png":  lambda p: plot_accuracy(rows, p),
        "fig_ablation_drop.png":      lambda p: plot_drop(rows, p),
        "fig_ablation_by_domain.png": lambda p: plot_by_domain(rows, p),
        "fig_ablation_overview.png":  lambda p: plot_overview(rows, p),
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