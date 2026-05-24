"""
Test 2 - Consistency metrics.

Reads result JSONs produced by runner_consistency.py and computes:

  1. Verdict consistency rate (headline)
       % of cases where all N runs produced the same verdict.

  2. Mean per-case stability
       Average of (most_common_verdict_count / N) across cases.
       Distinguishes "barely wobbled" from "essentially random".

  3. Score-margin variance
       Mean of (stddev of |total_a - total_b| across runs) across cases.
       Reveals knife-edge cases vs genuinely chaotic ones.

Outputs:
    evaluation/results/test2_metrics.csv          aggregate metrics
    evaluation/results/test2_per_case.csv         one row per case

Pure local computation, no LLM calls.

Usage:
    C:\Python313\python.exe evaluation/metrics_consistency.py
"""

import csv
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, pstdev

METRICS_DIR = Path(__file__).resolve().parent
RESULTS_DIR = METRICS_DIR / "results"
TEST2_DIR = RESULTS_DIR / "test2"

TEST2_CSV = RESULTS_DIR / "test2_metrics.csv"
TEST2_PER_CASE_CSV = RESULTS_DIR / "test2_per_case.csv"


def _read_json_tolerant(path: Path) -> dict:
    raw = path.read_bytes()
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return json.loads(raw.decode(enc))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
    return json.loads(raw.decode("utf-8", errors="replace"))


def load_runs() -> dict:
    """Returns {case_id: [run_payload, run_payload, ...]} sorted by run_id."""
    if not TEST2_DIR.exists():
        raise FileNotFoundError(f"No results directory at {TEST2_DIR}")
    cases: dict = {}
    for case_dir in sorted(TEST2_DIR.iterdir()):
        if not case_dir.is_dir():
            continue
        run_files = sorted(case_dir.glob("run_*.json"))
        if not run_files:
            continue
        cases[case_dir.name] = [_read_json_tolerant(p) for p in run_files]
    return cases


def pct(x: float) -> float:
    return round(x * 100, 1)


def case_verdicts(runs: list) -> list:
    return [r["result"].get("decision") for r in runs]


def case_score_margins(runs: list) -> list:
    margins = []
    for r in runs:
        res = r["result"]
        a = res.get("option_a_total_score") or 0.0
        b = res.get("option_b_total_score") or 0.0
        margins.append(abs(a - b))
    return margins


def per_case_summary(cases: dict) -> list:
    rows = []
    for cid, runs in cases.items():
        verdicts = case_verdicts(runs)
        n = len(verdicts)
        counts = Counter(verdicts)
        modal_verdict, modal_count = counts.most_common(1)[0]
        stability = modal_count / n if n > 0 else 0.0
        margins = case_score_margins(runs)
        margin_mean = mean(margins) if margins else 0.0
        margin_std = pstdev(margins) if len(margins) > 1 else 0.0

        cdef = runs[0].get("case_definition", {}) if runs else {}
        rows.append({
            "case_id": cid,
            "domain": cdef.get("domain"),
            "difficulty": cdef.get("difficulty"),
            "expected_decision": cdef.get("expected_decision"),
            "n_runs": n,
            "modal_verdict": modal_verdict,
            "modal_count": modal_count,
            "stability_pct": pct(stability),
            "all_runs_agree": int(stability == 1.0),
            "verdict_sequence": "|".join(verdicts),
            "margin_mean": round(margin_mean, 4),
            "margin_std": round(margin_std, 4),
        })
    return rows


def aggregate_metrics(per_case_rows: list) -> dict:
    n_cases = len(per_case_rows)
    if n_cases == 0:
        return {"n_cases": 0}

    n_all_agree = sum(r["all_runs_agree"] for r in per_case_rows)
    consistency_rate = n_all_agree / n_cases

    mean_stability = mean(r["stability_pct"] for r in per_case_rows) / 100.0
    mean_margin_std = mean(r["margin_std"] for r in per_case_rows)
    mean_margin_mean = mean(r["margin_mean"] for r in per_case_rows)

    # Subgroup by difficulty
    by_diff = {}
    for diff in ("clear", "borderline"):
        subset = [r for r in per_case_rows if r["difficulty"] == diff]
        if not subset:
            continue
        sub_all_agree = sum(r["all_runs_agree"] for r in subset)
        by_diff[diff] = {
            "n": len(subset),
            "consistency_rate_pct": pct(sub_all_agree / len(subset)),
            "mean_stability_pct": pct(mean(r["stability_pct"] for r in subset) / 100.0),
            "mean_margin_std": round(mean(r["margin_std"] for r in subset), 4),
        }

    return {
        "n_cases": n_cases,
        "n_runs_per_case": per_case_rows[0]["n_runs"] if per_case_rows else 0,
        "consistency_rate_pct": pct(consistency_rate),
        "mean_stability_pct": pct(mean_stability),
        "mean_margin_std": round(mean_margin_std, 4),
        "mean_margin": round(mean_margin_mean, 4),
        "by_difficulty": by_diff,
    }


def write_per_case_csv(rows: list, path: Path) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def write_aggregate_csv(agg: dict, path: Path) -> None:
    rows = [
        {"metric": "n_cases", "value": agg.get("n_cases")},
        {"metric": "n_runs_per_case", "value": agg.get("n_runs_per_case")},
        {"metric": "consistency_rate_pct", "value": agg.get("consistency_rate_pct")},
        {"metric": "mean_stability_pct", "value": agg.get("mean_stability_pct")},
        {"metric": "mean_margin_std", "value": agg.get("mean_margin_std")},
        {"metric": "mean_margin", "value": agg.get("mean_margin")},
    ]
    for diff, m in (agg.get("by_difficulty") or {}).items():
        rows.append({"metric": f"{diff}__consistency_rate_pct", "value": m["consistency_rate_pct"]})
        rows.append({"metric": f"{diff}__mean_stability_pct", "value": m["mean_stability_pct"]})
        rows.append({"metric": f"{diff}__mean_margin_std", "value": m["mean_margin_std"]})
        rows.append({"metric": f"{diff}__n", "value": m["n"]})

    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["metric", "value"])
        w.writeheader()
        w.writerows(rows)


def print_summary(agg: dict, per_case_rows: list) -> None:
    bar = "-" * 64
    print(bar)
    print(" Test 2 - Consistency")
    print(bar)
    print(f" Cases             : {agg['n_cases']}")
    print(f" Runs per case     : {agg['n_runs_per_case']}")
    print()
    print(f" Verdict consistency rate : {agg['consistency_rate_pct']}%   "
          f"(all-N-agree on this fraction of cases)")
    print(f" Mean per-case stability  : {agg['mean_stability_pct']}%   "
          f"(avg modal-count / N)")
    print(f" Mean score-margin stddev : {agg['mean_margin_std']}   "
          f"(higher = noisier scoring)")
    print(f" Mean score margin        : {agg['mean_margin']}   "
          f"(close to 0 = knife-edge)")
    print()

    by_diff = agg.get("by_difficulty") or {}
    if by_diff:
        print(" By difficulty:")
        print(f"   {'slice':<12} {'n':>3} {'consistency':>14} {'stability':>12} {'margin_std':>12}")
        for d in ("clear", "borderline"):
            if d in by_diff:
                m = by_diff[d]
                print(f"   {d:<12} {m['n']:>3} {m['consistency_rate_pct']:>13}% "
                      f"{m['mean_stability_pct']:>11}% {m['mean_margin_std']:>12}")
        print()

    print(" Per-case detail:")
    header = (f"   {'case_id':<10} {'diff':<10} {'expected':<10} "
              f"{'modal':<10} {'stab':>5}  {'sequence'}")
    print(header)
    for r in per_case_rows:
        print(f"   {r['case_id']:<10} {r['difficulty']:<10} {r['expected_decision']:<10} "
              f"{r['modal_verdict']:<10} {r['stability_pct']:>4}%  {r['verdict_sequence']}")


def main() -> int:
    cases = load_runs()
    if not cases:
        print("No Test 2 results found. Run runner_consistency.py first.")
        return 1

    print(f"Loaded {len(cases)} case folder(s) from {TEST2_DIR.relative_to(METRICS_DIR.parent)}")
    print()

    per_case = per_case_summary(cases)
    agg = aggregate_metrics(per_case)

    write_per_case_csv(per_case, TEST2_PER_CASE_CSV)
    write_aggregate_csv(agg, TEST2_CSV)

    print_summary(agg, per_case)

    print()
    print("CSVs written:")
    print(f"  {TEST2_CSV.relative_to(METRICS_DIR.parent)}")
    print(f"  {TEST2_PER_CASE_CSV.relative_to(METRICS_DIR.parent)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())