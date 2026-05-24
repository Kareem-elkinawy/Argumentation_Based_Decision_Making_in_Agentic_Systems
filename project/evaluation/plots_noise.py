"""
Test 3 - Noise / robustness plots.

Reads CSVs from metrics_noise.py and produces:

  fig_noise_flip_rates.png       per-perturbation flip rate, with LLM noise floor line
  fig_noise_accuracy.png         accuracy under each perturbation vs Test 1 baseline
  fig_noise_net_robustness.png   flip_rate - noise_floor per perturbation
  fig_noise_overview.png         2x2 summary panel

Requires: matplotlib, numpy

Usage:
    C:\Python313\python.exe evaluation/plots_noise.py
"""

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PLOTS_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PLOTS_DIR / "results"
FIGURES_DIR = PLOTS_DIR / "figures"

TEST3_CSV = RESULTS_DIR / "test3_metrics.csv"
TEST2_CSV = RESULTS_DIR / "test2_metrics.csv"
TEST1_CSV = RESULTS_DIR / "test1_metrics.csv"

CORRECT_COLOR = "#2a9d8f"
WRONG_COLOR = "#e76f51"
NEUTRAL_COLOR = "#4a7ab8"
ACCENT_COLOR = "#f4a261"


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


def load_test3() -> list:
    if not TEST3_CSV.exists():
        raise FileNotFoundError(f"Missing {TEST3_CSV}. Run metrics_noise.py first.")
    rows = []
    with open(TEST3_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            row["n"] = int(row["n"])
            row["flips"] = int(row["flips"])
            row["correct"] = int(row["correct"])
            row["flip_rate_pct"] = float(row["flip_rate_pct"])
            row["accuracy_pct"] = float(row["accuracy_pct"])
            row["net_robustness_pct"] = float(row["net_robustness_pct"])
            rows.append(row)
    return rows


def load_noise_floor_pct() -> float:
    if not TEST2_CSV.exists():
        return 12.0
    with open(TEST2_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["metric"] == "mean_stability_pct":
                try:
                    return round(100.0 - float(row["value"]), 1)
                except ValueError:
                    pass
    return 12.0


def load_baseline_accuracy_pct() -> float:
    if not TEST1_CSV.exists():
        return None
    with open(TEST1_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("slice") == "overall":
                try:
                    return float(row["accuracy"])
                except (KeyError, ValueError, TypeError):
                    pass
    return None


def _annotate(ax, rects, fmt="{:.1f}%", offset=1.2):
    for r in rects:
        h = r.get_height()
        if h is None or np.isnan(h):
            continue
        ax.text(r.get_x() + r.get_width() / 2, h + offset, fmt.format(h),
                ha="center", va="bottom", fontsize=9)


# Order perturbations consistently across plots
ORDER = ["paraphrase", "distractor", "typos", "reorder"]


def _ordered(rows: list) -> list:
    by = {r["perturbation"]: r for r in rows}
    return [by[p] for p in ORDER if p in by]


def _flip_color(flip_rate, noise_floor):
    excess = flip_rate - noise_floor
    if excess <= 5: return CORRECT_COLOR
    if excess <= 15: return NEUTRAL_COLOR
    if excess <= 30: return ACCENT_COLOR
    return WRONG_COLOR


def plot_flip_rates(rows: list, noise_floor: float, save_to: Path) -> None:
    rows = _ordered(rows)
    labels = [r["perturbation"] for r in rows]
    flips = [r["flip_rate_pct"] for r in rows]
    colors = [_flip_color(f, noise_floor) for f in flips]

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    rects = ax.bar(labels, flips, color=colors, edgecolor="black", linewidth=0.5)
    _annotate(ax, rects)
    ax.axhline(noise_floor, color="black", linestyle="--", linewidth=1.5,
               label=f"LLM noise floor: {noise_floor:.1f}%")
    ax.set_ylim(0, max(100, max(flips, default=0) + 10))
    ax.set_ylabel("Flip rate (%)")
    ax.set_title("Flip rate per perturbation  (vs clean baseline verdict)")
    ax.legend(loc="upper right")
    fig.savefig(save_to)
    plt.close(fig)


def plot_accuracy(rows: list, baseline_acc: float, save_to: Path) -> None:
    rows = _ordered(rows)
    labels = ["clean\n(Test 1)"] + [r["perturbation"] for r in rows]
    accs = [baseline_acc if baseline_acc is not None else 0.0] + [r["accuracy_pct"] for r in rows]

    def _acc_color(v):
        if v >= 85: return CORRECT_COLOR
        if v >= 70: return NEUTRAL_COLOR
        if v >= 55: return ACCENT_COLOR
        return WRONG_COLOR

    colors = [_acc_color(v) for v in accs]
    colors[0] = "#9b9b9b"  # gray for baseline reference

    fig, ax = plt.subplots(figsize=(8, 4.8))
    rects = ax.bar(labels, accs, color=colors, edgecolor="black", linewidth=0.5)
    _annotate(ax, rects)
    if baseline_acc is not None:
        ax.axhline(baseline_acc, color="black", linestyle=":", linewidth=1.2,
                   label=f"Baseline: {baseline_acc:.1f}%")
        ax.legend(loc="lower right")
    ax.set_ylim(0, 110)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy under each perturbation")
    fig.savefig(save_to)
    plt.close(fig)


def plot_net_robustness(rows: list, save_to: Path) -> None:
    rows = _ordered(rows)
    labels = [r["perturbation"] for r in rows]
    nets = [r["net_robustness_pct"] for r in rows]

    def _net_color(v):
        if v <= 5: return CORRECT_COLOR
        if v <= 15: return NEUTRAL_COLOR
        if v <= 30: return ACCENT_COLOR
        return WRONG_COLOR

    colors = [_net_color(v) for v in nets]

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    rects = ax.bar(labels, nets, color=colors, edgecolor="black", linewidth=0.5)
    _annotate(ax, rects, fmt="{:+.1f}%")
    ax.axhline(0, color="black", linewidth=0.8)
    upper = max(nets, default=0) + 10
    lower = min(min(nets, default=0), 0) - 5
    ax.set_ylim(lower, max(upper, 20))
    ax.set_ylabel("Net robustness (%)")
    ax.set_title("Net robustness  (flip rate - LLM noise floor)")
    fig.savefig(save_to)
    plt.close(fig)


def plot_overview(rows: list, noise_floor: float, baseline_acc: float,
                  save_to: Path) -> None:
    rows = _ordered(rows)
    labels = [r["perturbation"] for r in rows]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # (0,0) Flip rate
    ax = axes[0, 0]
    flips = [r["flip_rate_pct"] for r in rows]
    colors = [_flip_color(f, noise_floor) for f in flips]
    rects = ax.bar(labels, flips, color=colors, edgecolor="black", linewidth=0.5)
    _annotate(ax, rects)
    ax.axhline(noise_floor, color="black", linestyle="--", linewidth=1.3,
               label=f"Noise floor: {noise_floor:.1f}%")
    ax.set_ylim(0, max(100, max(flips, default=0) + 10))
    ax.set_ylabel("Flip rate (%)")
    ax.set_title("Flip rate per perturbation")
    ax.legend(loc="upper right", fontsize=9)

    # (0,1) Accuracy
    ax = axes[0, 1]
    acc_labels = ["clean"] + labels
    accs = [baseline_acc if baseline_acc is not None else 0.0] + [r["accuracy_pct"] for r in rows]

    def _acc_color(v):
        if v >= 85: return CORRECT_COLOR
        if v >= 70: return NEUTRAL_COLOR
        if v >= 55: return ACCENT_COLOR
        return WRONG_COLOR
    acc_colors = [_acc_color(v) for v in accs]
    acc_colors[0] = "#9b9b9b"
    rects = ax.bar(acc_labels, accs, color=acc_colors, edgecolor="black", linewidth=0.5)
    _annotate(ax, rects)
    if baseline_acc is not None:
        ax.axhline(baseline_acc, color="black", linestyle=":", linewidth=1.2)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy under perturbation")

    # (1,0) Net robustness
    ax = axes[1, 0]
    nets = [r["net_robustness_pct"] for r in rows]

    def _net_color(v):
        if v <= 5: return CORRECT_COLOR
        if v <= 15: return NEUTRAL_COLOR
        if v <= 30: return ACCENT_COLOR
        return WRONG_COLOR
    rects = ax.bar(labels, nets, color=[_net_color(v) for v in nets],
                   edgecolor="black", linewidth=0.5)
    _annotate(ax, rects, fmt="{:+.1f}%")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylim(min(min(nets, default=0), 0) - 5, max(max(nets, default=0) + 10, 20))
    ax.set_ylabel("Net robustness (%)")
    ax.set_title("Net robustness (flip - noise floor)")

    # (1,1) Per-perturbation flips vs correct (stacked-style)
    ax = axes[1, 1]
    n_vals = [r["n"] for r in rows]
    flips = [r["flips"] for r in rows]
    correct = [r["correct"] for r in rows]
    x = np.arange(len(labels))
    width = 0.35
    rects1 = ax.bar(x - width / 2, flips, width, label="Flips vs clean",
                    color=WRONG_COLOR, edgecolor="black", linewidth=0.4)
    rects2 = ax.bar(x + width / 2, correct, width, label="Correct vs truth",
                    color=CORRECT_COLOR, edgecolor="black", linewidth=0.4)
    _annotate(ax, rects1, fmt="{:.0f}", offset=0.15)
    _annotate(ax, rects2, fmt="{:.0f}", offset=0.15)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(n_vals, default=10) + 2)
    ax.set_ylabel(f"Count (out of n={max(n_vals, default=0)})")
    ax.set_title("Raw counts: flips vs correct")
    ax.legend(loc="upper right", fontsize=9)

    fig.suptitle("Test 3 - Noise / Robustness overview", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_to)
    plt.close(fig)


def main() -> int:
    if not TEST3_CSV.exists():
        print("Missing test3_metrics.csv. Run metrics_noise.py first.")
        return 1
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    rows = load_test3()
    noise_floor = load_noise_floor_pct()
    baseline_acc = load_baseline_accuracy_pct()

    figs = {
        "fig_noise_flip_rates.png":     lambda p: plot_flip_rates(rows, noise_floor, p),
        "fig_noise_accuracy.png":       lambda p: plot_accuracy(rows, baseline_acc, p),
        "fig_noise_net_robustness.png": lambda p: plot_net_robustness(rows, p),
        "fig_noise_overview.png":       lambda p: plot_overview(rows, noise_floor, baseline_acc, p),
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