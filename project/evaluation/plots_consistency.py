"""
Test 2 - Consistency plots.

Reads CSVs from metrics_consistency.py and produces:

  fig_consistency_summary.png    headline bar: consistency-rate / stability / margin-std
  fig_consistency_per_case.png   per-case stability bars colored by full-agreement
  fig_consistency_verdicts.png   per-case verdict-sequence grid (heat-strip per case)
  fig_consistency_by_difficulty.png   consistency rate split by clear vs borderline
  fig_consistency_score_margin.png    score margin per case grouped by domain

Pure local computation, no LLM calls.

Requires: matplotlib, numpy

Usage:
    C:\Python313\python.exe evaluation/plots_consistency.py
"""

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np


PLOTS_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PLOTS_DIR / "results"
FIGURES_DIR = PLOTS_DIR / "figures"

AGG_CSV = RESULTS_DIR / "test2_metrics.csv"
PER_CASE_CSV = RESULTS_DIR / "test2_per_case.csv"


# Same palette as plots.py
CORRECT_COLOR = "#2a9d8f"   # green - good
WRONG_COLOR = "#e76f51"     # red - bad
NEUTRAL_COLOR = "#4a7ab8"   # blue - neutral
ACCENT_COLOR = "#f4a261"    # orange - warning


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


def load_aggregate() -> dict:
    if not AGG_CSV.exists():
        raise FileNotFoundError(f"Missing {AGG_CSV}. Run metrics_consistency.py first.")
    out = {}
    with open(AGG_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            v = row["value"]
            try:
                out[row["metric"]] = float(v)
            except (ValueError, TypeError):
                out[row["metric"]] = v
    return out


def load_per_case() -> list:
    if not PER_CASE_CSV.exists():
        raise FileNotFoundError(f"Missing {PER_CASE_CSV}. Run metrics_consistency.py first.")
    rows = []
    with open(PER_CASE_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            row["stability_pct"] = float(row["stability_pct"])
            row["margin_std"] = float(row["margin_std"])
            row["margin_mean"] = float(row["margin_mean"])
            row["n_runs"] = int(row["n_runs"])
            row["modal_count"] = int(row["modal_count"])
            row["all_runs_agree"] = int(row["all_runs_agree"])
            row["verdicts"] = row["verdict_sequence"].split("|")
            rows.append(row)
    return rows


def _annotate(ax, rects, fmt="{:.1f}%", offset=1.2):
    for r in rects:
        h = r.get_height()
        if h is None or np.isnan(h):
            continue
        ax.text(r.get_x() + r.get_width() / 2, h + offset, fmt.format(h),
                ha="center", va="bottom", fontsize=9)


def _stability_color(stab_pct):
    if stab_pct >= 100: return CORRECT_COLOR
    if stab_pct >= 80: return NEUTRAL_COLOR
    if stab_pct >= 60: return ACCENT_COLOR
    return WRONG_COLOR


# ---------------------------------------------------------------------------
# 1. Headline summary bar
# ---------------------------------------------------------------------------

def plot_summary(agg: dict, save_to: Path) -> None:
    labels = ["Verdict consistency\nrate", "Mean per-case\nstability"]
    values = [agg.get("consistency_rate_pct", 0.0), agg.get("mean_stability_pct", 0.0)]
    colors = [_stability_color(values[0]), _stability_color(values[1])]

    fig, ax = plt.subplots(figsize=(6, 4.5))
    rects = ax.bar(labels, values, color=colors, edgecolor="black", linewidth=0.5)
    _annotate(ax, rects)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Score (%)")
    ax.set_title(f"Test 2 - Consistency  "
                 f"(n={int(agg.get('n_cases', 0))} cases x {int(agg.get('n_runs_per_case', 0))} runs)")
    fig.savefig(save_to)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. Per-case stability bar chart
# ---------------------------------------------------------------------------

def _plot_per_case_ax(ax, per_case: list) -> None:
    """Shared per-case stability plotting logic used by both standalone and overview."""
    domain_order = {"business": 0, "hiring": 1, "operations": 2, "tech": 3}
    rows = sorted(per_case, key=lambda r: (domain_order.get(r["domain"], 99), r["case_id"]))

    stab = [r["stability_pct"] for r in rows]
    colors = [_stability_color(v) for v in stab]

    # Build x positions with a gap of 1.5 between each domain group of 10
    gap = 1.5
    x = []
    for i in range(len(rows)):
        group = i // 10
        x.append(i + group * gap)
    x = np.array(x)

    ax.bar(x, stab, color=colors, edgecolor="black", linewidth=0.5, width=0.8)

    # Y-axis: 3 equal steps
    y_ticks = [0, 100 / 3, 200 / 3, 100]
    ax.set_yticks(y_ticks)
    ax.set_yticklabels(["0", "33", "67", "100"])
    ax.set_ylim(0, 108)
    ax.set_ylabel("Stability (%)")
    ax.set_title("Per-case stability (modal-verdict-count / N)")

    # X-axis: no individual labels, no tick marks
    ax.set_xticks(x)
    ax.set_xticklabels([""] * len(rows))
    ax.tick_params(axis="x", length=0)

    # Domain group labels centered under each group
    domain_labels = {0: "Business", 10: "Hiring", 20: "Operations", 30: "Technology"}
    for start_idx, label in domain_labels.items():
        group = start_idx // 10
        center = start_idx + 4.5 + group * gap
        ax.text(center, -6, label, ha="center", va="top", fontsize=10)

    # Vertical separators between domain groups
    for g in range(1, 4):
        sep = g * 10 + (g - 1) * gap + gap / 2 - 0.5 - gap / 2
        sep = (g * 10 - 0.5) + (g - 1) * gap + gap / 2
        ax.axvline(x=sep, color="gray", linewidth=0.8, linestyle="--", alpha=0.5)

    legend_elems = [
        Patch(facecolor=CORRECT_COLOR, label="100% (all runs agree)"),
        Patch(facecolor=NEUTRAL_COLOR, label="80-99%"),
        Patch(facecolor=ACCENT_COLOR,  label="60-79%"),
        Patch(facecolor=WRONG_COLOR,   label="<60%"),
    ]
    ax.legend(handles=legend_elems, loc="lower right", fontsize=9)


def plot_per_case(per_case: list, save_to: Path) -> None:
    if not per_case:
        return
    fig, ax = plt.subplots(figsize=(11, 4))
    _plot_per_case_ax(ax, per_case)
    fig.savefig(save_to, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Verdict-sequence grid (heat strip per case)
# ---------------------------------------------------------------------------

def plot_verdict_grid(per_case: list, save_to: Path) -> None:
    if not per_case:
        return
    rows = sorted(per_case, key=lambda r: (r["difficulty"], r["case_id"]))
    n_cases = len(rows)
    n_runs = max(len(r["verdicts"]) for r in rows)

    # Map: OPTION_A -> 0 (blue), OPTION_B -> 1 (orange), other -> NaN
    grid = np.full((n_cases, n_runs), np.nan)
    for i, r in enumerate(rows):
        for j, v in enumerate(r["verdicts"]):
            if v == "OPTION_A":
                grid[i, j] = 0
            elif v == "OPTION_B":
                grid[i, j] = 1

    fig, ax = plt.subplots(figsize=(7, max(4, n_cases * 0.35)))
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap([NEUTRAL_COLOR, ACCENT_COLOR])
    im = ax.imshow(grid, cmap=cmap, vmin=0, vmax=1, aspect="auto")

    ax.set_xticks(range(n_runs))
    ax.set_xticklabels([f"run {i+1}" for i in range(n_runs)], fontsize=9)
    ax.set_yticks(range(n_cases))
    ax.set_yticklabels([f"{r['case_id']} ({r['difficulty'][:5]}, exp={r['expected_decision'][-1]})"
                        for r in rows], fontsize=9)
    ax.set_title("Per-run verdicts  (blue=A, orange=B)")

    for i, r in enumerate(rows):
        for j, v in enumerate(r["verdicts"]):
            txt = "A" if v == "OPTION_A" else ("B" if v == "OPTION_B" else "?")
            ax.text(j, i, txt, ha="center", va="center",
                    color="white", fontsize=10, fontweight="bold")

    ax.grid(False)
    legend_elems = [
        Patch(facecolor=NEUTRAL_COLOR, label="OPTION_A"),
        Patch(facecolor=ACCENT_COLOR,  label="OPTION_B"),
    ]
    ax.legend(handles=legend_elems, loc="upper right", bbox_to_anchor=(1.25, 1), fontsize=9)
    fig.tight_layout()
    fig.savefig(save_to)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. 2x2 overview
# ---------------------------------------------------------------------------

def plot_consistency_by_difficulty(agg: dict, save_to: Path) -> None:
    clear_pct = agg.get("clear__consistency_rate_pct")
    bord_pct = agg.get("borderline__consistency_rate_pct")
    if clear_pct is None or bord_pct is None:
        return

    fig, ax = plt.subplots(figsize=(6, 4.5))
    rects = ax.bar(["clear", "borderline"], [clear_pct, bord_pct],
                   color=[CORRECT_COLOR, ACCENT_COLOR], edgecolor="black", linewidth=0.5)
    _annotate(ax, rects)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Consistency rate (%)")
    ax.set_title("Consistency rate by difficulty")
    fig.tight_layout()
    fig.savefig(save_to, bbox_inches="tight")
    plt.close(fig)


def plot_score_margin(per_case: list, save_to: Path) -> None:
    domain_order = {"business": 0, "hiring": 1, "operations": 2, "tech": 3}
    margin_rows = sorted(per_case, key=lambda r: (domain_order.get(r["domain"], 99), r["case_id"]))
    means = [r["margin_mean"] for r in margin_rows]
    stds = [r["margin_std"] for r in margin_rows]

    gap = 1.5
    x = np.array([i + (i // 10) * gap for i in range(len(margin_rows))])

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.errorbar(x, means, yerr=stds, fmt="o", color=NEUTRAL_COLOR,
                ecolor=ACCENT_COLOR, capsize=4)

    ax.set_xticks(x)
    ax.set_xticklabels([""] * len(margin_rows))
    ax.tick_params(axis="x", length=0)

    domain_labels = {0: "Business", 10: "Hiring", 20: "Operations", 30: "Technology"}
    for start_idx, label in domain_labels.items():
        group = start_idx // 10
        center = start_idx + 4.5 + group * gap
        ax.text(center, -0.6, label, ha="center", va="top", fontsize=9)

    for g in range(1, 4):
        sep = (g * 10 - 0.5) + (g - 1) * gap + gap / 2
        ax.axvline(x=sep, color="gray", linewidth=0.8, linestyle="--", alpha=0.5)

    ax.set_ylabel("|score_A - score_B|")
    ax.set_title("Score margin per case (mean +/- std)")
    ax.axhline(0, color="black", linewidth=0.7)
    fig.tight_layout()
    fig.savefig(save_to, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    if not AGG_CSV.exists() or not PER_CASE_CSV.exists():
        print("Missing CSVs. Run metrics_consistency.py first.")
        return 1

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    agg = load_aggregate()
    per_case = load_per_case()

    figs = {
        "fig_consistency_summary.png":  lambda p: plot_summary(agg, p),
        "fig_consistency_per_case.png": lambda p: plot_per_case(per_case, p),
        "fig_consistency_verdicts.png": lambda p: plot_verdict_grid(per_case, p),
        "fig_consistency_by_difficulty.png": lambda p: plot_consistency_by_difficulty(agg, p),
        "fig_consistency_score_margin.png":  lambda p: plot_score_margin(per_case, p),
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