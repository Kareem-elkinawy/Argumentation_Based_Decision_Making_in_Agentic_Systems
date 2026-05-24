"""
Test 4 - Ablation metrics.

Reads result JSONs from evaluation/results/test4/<ablation>/ and compares
accuracy against the full-pipeline baseline from evaluation/results/test1_5/.

For each ablation reports:
  - Accuracy (overall, by domain, by difficulty)
  - Accuracy drop vs baseline
  - Correct / total counts

Ablations covered: extractor, judge, advocate_a, advocate_b, critic_a, critic_b
Baseline: full pipeline results from Test 1+5 (no ablation)

Outputs:
    evaluation/results/test4_metrics.csv      one row per ablation + baseline
    evaluation/results/test4_per_case.csv     one row per case per ablation

Pure local computation, no LLM calls.

Usage:
    C:\Python313\python.exe evaluation/metrics_ablation.py
"""

import csv
import json
import sys
from pathlib import Path

METRICS_DIR = Path(__file__).resolve().parent
RESULTS_DIR = METRICS_DIR / "results"
TEST1_5_DIR = RESULTS_DIR / "test1_5"
TEST4_DIR   = RESULTS_DIR / "test4"

TEST4_CSV          = RESULTS_DIR / "test4_metrics.csv"
TEST4_PER_CASE_CSV = RESULTS_DIR / "test4_per_case.csv"

ABLATIONS = ["extractor", "judge", "advocate_a", "advocate_b", "critic_a", "critic_b"]


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _read_json_tolerant(path: Path) -> dict:
    raw = path.read_bytes()
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return json.loads(raw.decode(enc))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
    return json.loads(raw.decode("utf-8", errors="replace"))


def pct(x: float) -> float:
    return round(x * 100, 1)


def _load_dir(directory: Path) -> list:
    """Load all non-failed JSON files from a directory."""
    if not directory.exists():
        return []
    results = []
    for path in sorted(directory.glob("*.json")):
        if path.name.startswith("_"):
            continue
        results.append(_read_json_tolerant(path))
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Accuracy computation
# ─────────────────────────────────────────────────────────────────────────────

def _accuracy_for(records: list) -> dict:
    """records: list of {case_id, expected, predicted, domain, difficulty}"""
    n = len(records)
    if n == 0:
        return {"n": 0, "correct": 0, "accuracy_pct": None}
    correct = sum(1 for r in records if r["predicted"] == r["expected"])
    return {"n": n, "correct": correct, "accuracy_pct": pct(correct / n)}


def _to_records(loaded: list, ablation: str) -> list:
    rows = []
    for r in loaded:
        cdef = r.get("case_definition") or r
        result = r.get("result", r)
        rows.append({
            "case_id":   cdef.get("case_id") or r.get("case_id"),
            "ablation":  ablation,
            "domain":    cdef.get("domain"),
            "difficulty": cdef.get("difficulty"),
            "expected":  cdef.get("expected_decision"),
            "predicted": result.get("decision"),
        })
    return rows


def compute_ablation_metrics(records: list, ablation: str, baseline_acc: float) -> dict:
    overall = _accuracy_for(records)
    acc = overall["accuracy_pct"]
    drop = round(baseline_acc - acc, 1) if (acc is not None and baseline_acc is not None) else None

    by_domain = {}
    for domain in sorted({r["domain"] for r in records if r["domain"]}):
        sub = [r for r in records if r["domain"] == domain]
        by_domain[domain] = _accuracy_for(sub)

    by_diff = {}
    for diff in ("clear", "borderline"):
        sub = [r for r in records if r["difficulty"] == diff]
        if sub:
            by_diff[diff] = _accuracy_for(sub)

    return {
        "ablation":      ablation,
        "n":             overall["n"],
        "correct":       overall["correct"],
        "accuracy_pct":  acc,
        "accuracy_drop": drop,
        "by_domain":     by_domain,
        "by_difficulty": by_diff,
    }


# ─────────────────────────────────────────────────────────────────────────────
# CSV writers
# ─────────────────────────────────────────────────────────────────────────────

def write_aggregate_csv(rows: list, path: Path) -> None:
    """One row per ablation (+ baseline). Includes domain/difficulty slices."""
    fieldnames = [
        "ablation", "n", "correct", "accuracy_pct", "accuracy_drop",
        "clear_accuracy_pct", "borderline_accuracy_pct",
        "business_accuracy_pct", "tech_accuracy_pct",
        "hiring_accuracy_pct", "operations_accuracy_pct",
    ]
    out_rows = []
    for m in rows:
        row = {
            "ablation":       m["ablation"],
            "n":              m["n"],
            "correct":        m["correct"],
            "accuracy_pct":   m["accuracy_pct"],
            "accuracy_drop":  m["accuracy_drop"],
        }
        for diff in ("clear", "borderline"):
            dm = m["by_difficulty"].get(diff, {})
            row[f"{diff}_accuracy_pct"] = dm.get("accuracy_pct")
        for domain in ("business", "tech", "hiring", "operations"):
            dm = m["by_domain"].get(domain, {})
            row[f"{domain}_accuracy_pct"] = dm.get("accuracy_pct")
        out_rows.append(row)

    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(out_rows)


def write_per_case_csv(all_records: list, path: Path) -> None:
    if not all_records:
        return
    fieldnames = ["ablation", "case_id", "domain", "difficulty",
                  "expected", "predicted", "correct"]
    rows = [
        {**r, "correct": int(r["predicted"] == r["expected"])}
        for r in all_records
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Print summary
# ─────────────────────────────────────────────────────────────────────────────

def print_summary(metrics_rows: list) -> None:
    bar = "-" * 72
    print(bar)
    print(" Test 4 - Ablation")
    print(bar)
    print(f"  {'ablation':<16} {'n':>4} {'correct':>8} {'accuracy':>10} {'drop':>8}")
    for m in metrics_rows:
        acc_str  = f"{m['accuracy_pct']:.1f}%" if m["accuracy_pct"] is not None else "  n/a "
        drop_str = f"{m['accuracy_drop']:+.1f}%" if m["accuracy_drop"] is not None else "   n/a"
        print(f"  {m['ablation']:<16} {m['n']:>4} {m['correct']:>8} {acc_str:>10} {drop_str:>8}")
    print()
    print(" By domain:")
    domains = ["business", "tech", "hiring", "operations"]
    print(f"  {'ablation':<16} " + "  ".join(f"{d:<12}" for d in domains))
    for m in metrics_rows:
        domain_str = "  ".join(
            f"{(m['by_domain'].get(d) or {}).get('accuracy_pct', 'n/a')!s:<12}"
            for d in domains
        )
        print(f"  {m['ablation']:<16} {domain_str}")
    print()
    print(" By difficulty:")
    print(f"  {'ablation':<16} {'clear':>10} {'borderline':>12}")
    for m in metrics_rows:
        c = (m["by_difficulty"].get("clear") or {}).get("accuracy_pct")
        b = (m["by_difficulty"].get("borderline") or {}).get("accuracy_pct")
        c_str = f"{c:.1f}%" if c is not None else "n/a"
        b_str = f"{b:.1f}%" if b is not None else "n/a"
        print(f"  {m['ablation']:<16} {c_str:>10} {b_str:>12}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> int:
    # Load baseline
    baseline_loaded = _load_dir(TEST1_5_DIR)
    if not baseline_loaded:
        print(f"No baseline results at {TEST1_5_DIR}. Run runner.py first.")
        return 1

    baseline_records = _to_records(baseline_loaded, "baseline")
    baseline_metrics = compute_ablation_metrics(baseline_records, "baseline", baseline_acc=None)
    baseline_metrics["accuracy_drop"] = 0.0
    baseline_acc = baseline_metrics["accuracy_pct"]

    print(f"Loaded baseline: {len(baseline_records)} cases  "
          f"(accuracy: {baseline_acc}%)")

    all_metrics = [baseline_metrics]
    all_records = list(baseline_records)

    # Load each ablation
    missing = []
    for ablation in ABLATIONS:
        abl_dir = TEST4_DIR / ablation
        loaded = _load_dir(abl_dir)
        if not loaded:
            missing.append(ablation)
            print(f"  [skip] {ablation}: no results found at {abl_dir.relative_to(METRICS_DIR.parent)}")
            continue
        records = _to_records(loaded, ablation)
        metrics = compute_ablation_metrics(records, ablation, baseline_acc)
        all_metrics.append(metrics)
        all_records.extend(records)
        print(f"  Loaded {ablation}: {len(records)} cases  "
              f"(accuracy: {metrics['accuracy_pct']}%  drop: {metrics['accuracy_drop']:+.1f}%)")

    if len(all_metrics) == 1:
        print("No ablation results found. Run runner_ablation.py first.")
        return 1

    print()

    write_aggregate_csv(all_metrics, TEST4_CSV)
    write_per_case_csv(all_records, TEST4_PER_CASE_CSV)

    print_summary(all_metrics)

    print()
    print("CSVs written:")
    print(f"  {TEST4_CSV.relative_to(METRICS_DIR.parent)}")
    print(f"  {TEST4_PER_CASE_CSV.relative_to(METRICS_DIR.parent)}")
    if missing:
        print(f"\n  [not yet run]: {missing}")
    return 0


if __name__ == "__main__":
    sys.exit(main())