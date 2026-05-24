"""
Test 2 - Consistency plots.

Reads CSVs from metrics_consistency.py and produces:

  fig_consistency_summary.png    headline bar: consistency-rate / stability / margin-std
  fig_consistency_per_case.png   per-case stability bars colored by full-agreement
  fig_consistency_verdicts.png   per-case verdict-sequence grid (heat-strip per case)
  fig_consistency_overview.png   2x2 summary panel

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

def plot_per_case(per_case: list, save_to: Path) -> None:
    if not per_case:
        return
    rows = sorted(per_case, key=lambda r: (r["difficulty"], -r["stability_pct"], r["case_id"]))

    ids = [r["case_id"] for r in rows]
    stab = [r["stability_pct"] for r in rows]
    diffs = [r["difficulty"] for r in rows]
    colors = [_stability_color(v) for v in stab]

    fig, ax = plt.subplots(figsize=(11, 5))
    rects = ax.bar(ids, stab, color=colors, edgecolor="black", linewidth=0.5)
    _annotate(ax, rects)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Stability (%)")
    ax.set_title("Per-case stability (modal-verdict-count / N)")
    ax.set_xticks(range(len(ids)))
    ax.set_xticklabels([f"{cid}\n({d})" for cid, d in zip(ids, diffs)], fontsize=9)

    legend_elems = [
        Patch(facecolor=CORRECT_COLOR, label="100% (all runs agree)"),
        Patch(facecolor=NEUTRAL_COLOR, label="80-99%"),
        Patch(facecolor=ACCENT_COLOR,  label="60-79%"),
        Patch(facecolor=WRONG_COLOR,   label="<60%"),
    ]
    ax.legend(handles=legend_elems, loc="lower right", fontsize=9)
    fig.savefig(save_to)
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

def plot_overview(agg: dict, per_case: list, save_to: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # ----- (0,0) Headline -----
    ax = axes[0, 0]
    labels = ["Consistency\nrate", "Per-case\nstability"]
    values = [agg.get("consistency_rate_pct", 0.0), agg.get("mean_stability_pct", 0.0)]
    colors = [_stability_color(v) for v in values]
    rects = ax.bar(labels, values, color=colors, edgecolor="black", linewidth=0.5)
    _annotate(ax, rects)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Score (%)")
    ax.set_title("Headline metrics")

    # ----- (0,1) By difficulty -----
    ax = axes[0, 1]
    clear_pct = agg.get("clear__consistency_rate_pct")
    bord_pct = agg.get("borderline__consistency_rate_pct")
    if clear_pct is not None and bord_pct is not None:
        rects = ax.bar(["clear", "borderline"], [clear_pct, bord_pct],
                       color=[CORRECT_COLOR, ACCENT_COLOR], edgecolor="black", linewidth=0.5)
        _annotate(ax, rects)
        ax.set_ylim(0, 110)
        ax.set_ylabel("Consistency rate (%)")
        ax.set_title("Consistency by difficulty")
    else:
        ax.set_visible(False)

    # ----- (1,0) Per-case stability -----
    ax = axes[1, 0]
    rows = sorted(per_case, key=lambda r: (r["difficulty"], -r["stability_pct"]))
    ids = [r["case_id"] for r in rows]
    stab = [r["stability_pct"] for r in rows]
    colors = [_stability_color(v) for v in stab]
    rects = ax.bar(ids, stab, color=colors, edgecolor="black", linewidth=0.5)
    _annotate(ax, rects, offset=0.8)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Stability (%)")
    ax.set_title("Per-case stability")
    ax.tick_params(axis="x", labelsize=8, rotation=45)

    # ----- (1,1) Margin spread -----
    ax = axes[1, 1]
    ids = [r["case_id"] for r in rows]
    means = [r["margin_mean"] for r in rows]
    stds = [r["margin_std"] for r in rows]
    x = np.arange(len(ids))
    ax.errorbar(x, means, yerr=stds, fmt="o", color=NEUTRAL_COLOR,
                ecolor=ACCENT_COLOR, capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels(ids, rotation=45, fontsize=8)
    ax.set_ylabel("|score_A - score_B|")
    ax.set_title("Score margin per case (mean +/- std)")
    ax.axhline(0, color="black", linewidth=0.7)

    fig.suptitle("Test 2 - Consistency overview", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_to)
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
        "fig_consistency_overview.png": lambda p: plot_overview(agg, per_case, p),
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