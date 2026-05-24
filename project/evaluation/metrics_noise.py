"""
Test 3 - Noise / robustness metrics.

For each perturbation, computes:
  1. Raw flip rate         - % cases where perturbed verdict != clean verdict
  2. Accuracy under perturb - % cases where perturbed verdict matches ground truth
  3. Net robustness        - raw_flip_rate - LLM_noise_floor (from Test 2)

The LLM noise floor is read from evaluation/results/test2_metrics.csv (the
`mean_stability_pct` value). If Test 2 hasn't been run yet, falls back to 12%
(stand-in for 88% stability).

Outputs:
    evaluation/results/test3_metrics.csv     aggregate metrics per perturbation
    evaluation/results/test3_per_case.csv    one row per perturbed case

Pure local computation, no LLM calls.

Usage:
    C:\Python313\python.exe evaluation/metrics_noise.py
"""

import csv
import json
import sys
from pathlib import Path

METRICS_DIR = Path(__file__).resolve().parent
RESULTS_DIR = METRICS_DIR / "results"
TEST1_5_DIR = RESULTS_DIR / "test1_5"
TEST3_DIR = RESULTS_DIR / "test3"
TEST2_CSV = RESULTS_DIR / "test2_metrics.csv"

TEST3_CSV = RESULTS_DIR / "test3_metrics.csv"
TEST3_PER_CASE_CSV = RESULTS_DIR / "test3_per_case.csv"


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


def load_noise_floor_pct() -> float:
    """LLM-stochasticity noise floor = 100 - per_case_stability from Test 2.
    If Test 2 hasn't run yet, returns 12.0 (an assumed-typical value)."""
    if not TEST2_CSV.exists():
        print("[metrics] Test 2 results not found; using default noise floor of 12%.")
        return 12.0
    with open(TEST2_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["metric"] == "mean_stability_pct":
                try:
                    stab = float(row["value"])
                    return round(100.0 - stab, 1)
                except ValueError:
                    pass
    print("[metrics] mean_stability_pct missing from test2_metrics.csv; using default 12%.")
    return 12.0


def load_clean_verdicts() -> dict:
    """Returns {case_id: clean_verdict_from_test_1}."""
    if not TEST1_5_DIR.exists():
        raise FileNotFoundError(
            f"No clean baseline results at {TEST1_5_DIR}. Run runner.py first.")
    out = {}
    for path in sorted(TEST1_5_DIR.glob("*.json")):
        if path.name.startswith("_"):
            continue
        r = _read_json_tolerant(path)
        out[r["case_id"]] = r["result"].get("decision")
    return out


def load_perturbed_results() -> dict:
    """Returns {perturbation: [result_payload, ...]}."""
    if not TEST3_DIR.exists():
        raise FileNotFoundError(
            f"No Test 3 results at {TEST3_DIR}. Run runner_noise.py first.")
    out = {}
    for ptype_dir in sorted(TEST3_DIR.iterdir()):
        if not ptype_dir.is_dir():
            continue
        results = []
        for path in sorted(ptype_dir.glob("*.json")):
            if path.name.startswith("_"):
                continue
            results.append(_read_json_tolerant(path))
        if results:
            out[ptype_dir.name] = results
    return out


def per_case_summary(perturbed: dict, clean_verdicts: dict) -> list:
    rows = []
    for ptype, results in perturbed.items():
        for r in results:
            cdef = r["case_definition"]
            cid = cdef["case_id"]
            expected = cdef["expected_decision"]
            predicted = r["result"].get("decision")
            clean = clean_verdicts.get(cid)
            flipped = (clean is not None) and (predicted != clean)
            rows.append({
                "case_id": cid,
                "perturbation": ptype,
                "domain": cdef.get("domain"),
                "difficulty": cdef.get("difficulty"),
                "expected_decision": expected,
                "clean_verdict": clean,
                "perturbed_verdict": predicted,
                "flipped_vs_clean": int(flipped),
                "correct_vs_ground_truth": int(predicted == expected),
                "total_tokens": r.get("metadata", {}).get("total_tokens"),
            })
    return rows


def aggregate_metrics(per_case_rows: list, noise_floor_pct: float) -> dict:
    by_p: dict = {}
    for r in per_case_rows:
        by_p.setdefault(r["perturbation"], []).append(r)

    rows = []
    for ptype in sorted(by_p.keys()):
        cases = by_p[ptype]
        n = len(cases)
        flips = sum(c["flipped_vs_clean"] for c in cases)
        correct = sum(c["correct_vs_ground_truth"] for c in cases)
        flip_rate = (flips / n * 100) if n else 0.0
        accuracy = (correct / n * 100) if n else 0.0
        net = flip_rate - noise_floor_pct
        rows.append({
            "perturbation": ptype,
            "n": n,
            "flips": flips,
            "correct": correct,
            "flip_rate_pct": round(flip_rate, 1),
            "accuracy_pct": round(accuracy, 1),
            "net_robustness_pct": round(net, 1),
        })
    return {
        "noise_floor_pct": noise_floor_pct,
        "per_perturbation": rows,
    }


def write_aggregate_csv(agg: dict, path: Path) -> None:
    fieldnames = ["perturbation", "n", "flips", "correct",
                  "flip_rate_pct", "accuracy_pct", "net_robustness_pct"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in agg["per_perturbation"]:
            w.writerow({k: r[k] for k in fieldnames})


def write_per_case_csv(rows: list, path: Path) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def print_summary(agg: dict, per_case_rows: list) -> None:
    bar = "-" * 76
    print(bar)
    print(" Test 3 - Noise / Robustness")
    print(bar)
    print(f" LLM noise floor (from Test 2): {agg['noise_floor_pct']:.1f}% flip rate "
          f"(any flip rate above this is perturbation effect, not stochasticity)")
    print()
    print(f"  {'perturbation':<14} {'n':>3} {'flips':>6} {'correct':>8} "
          f"{'flip_rate':>10} {'accuracy':>9} {'net_robust':>11}")
    for r in agg["per_perturbation"]:
        net = r["net_robustness_pct"]
        net_str = f"{net:+.1f}%" if net != 0 else " 0.0%"
        print(f"  {r['perturbation']:<14} {r['n']:>3} {r['flips']:>6} {r['correct']:>8} "
              f"{r['flip_rate_pct']:>9}% {r['accuracy_pct']:>8}% {net_str:>11}")

    print()
    print(" Per-case detail:")
    print(f"   {'case_id':<10} {'perturb':<12} {'expected':<10} "
          f"{'clean':<10} {'perturbed':<10} {'flip':>5}")
    for r in sorted(per_case_rows, key=lambda x: (x["perturbation"], x["case_id"])):
        flip = "yes" if r["flipped_vs_clean"] else "no"
        print(f"   {r['case_id']:<10} {r['perturbation']:<12} {r['expected_decision']:<10} "
              f"{r['clean_verdict'] or 'n/a':<10} {r['perturbed_verdict'] or 'n/a':<10} {flip:>5}")


def main() -> int:
    noise_floor = load_noise_floor_pct()
    clean = load_clean_verdicts()
    perturbed = load_perturbed_results()
    if not perturbed:
        print("No Test 3 results found. Run runner_noise.py --combined first.")
        return 1

    print(f"Loaded {len(clean)} clean verdicts from {TEST1_5_DIR.relative_to(METRICS_DIR.parent)}")
    print(f"Loaded {sum(len(v) for v in perturbed.values())} perturbed results "
          f"({', '.join(f'{k}={len(v)}' for k, v in perturbed.items())})")
    print()

    per_case = per_case_summary(perturbed, clean)
    agg = aggregate_metrics(per_case, noise_floor)

    write_aggregate_csv(agg, TEST3_CSV)
    write_per_case_csv(per_case, TEST3_PER_CASE_CSV)

    print_summary(agg, per_case)

    print()
    print("CSVs written:")
    print(f"  {TEST3_CSV.relative_to(METRICS_DIR.parent)}")
    print(f"  {TEST3_PER_CASE_CSV.relative_to(METRICS_DIR.parent)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())