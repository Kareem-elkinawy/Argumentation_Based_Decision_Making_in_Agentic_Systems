"""
Test 1 + Test 5 metrics.

Reads result JSONs produced by runner.py and computes:
  Test 1 - Accuracy / F1
    - Accuracy, per-class accuracy
    - Confusion matrix
    - Precision / Recall / F1 per class
    - Macro-F1
    - Slices by domain and difficulty

  Test 5 - Faithfulness
    - Argument grounding         (advocates)
    - Opposing-claim grounding   (critics)
    - Justification grounding    (judge — lenient + strict)
    - Extraction completeness    (extractor — criterion + fact recall)
    - Relevance score sanity     (judge's scorer)

Outputs:
    evaluation/results/test1_metrics.csv
    evaluation/results/test5_metrics.csv
    evaluation/results/per_case_summary.csv

Pure local computation — no LLM calls.

Usage:
    C:\Python313\python.exe evaluation/metrics.py
"""

import csv
import json
import re
from pathlib import Path
from statistics import pstdev
from typing import Iterable

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────

METRICS_DIR = Path(__file__).resolve().parent
RESULTS_DIR = METRICS_DIR / "results"
TEST1_5_DIR = RESULTS_DIR / "test1_5"

TEST1_CSV = RESULTS_DIR / "test1_metrics.csv"
TEST5_CSV = RESULTS_DIR / "test5_metrics.csv"
PER_CASE_CSV = RESULTS_DIR / "per_case_summary.csv"


# ─────────────────────────────────────────────────────────────────────────────
# Result loading
# ─────────────────────────────────────────────────────────────────────────────

def _read_json_tolerant(path: Path) -> dict:
    """Load a JSON file, tolerating files written in cp1252 on Windows."""
    raw = path.read_bytes()
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return json.loads(raw.decode(enc))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
    # Last resort: replace undecodable bytes so we never crash on a single file
    return json.loads(raw.decode("utf-8", errors="replace"))


def load_results() -> list:
    """Load every case result JSON from results/test1_5/. Skips _failed.json."""
    if not TEST1_5_DIR.exists():
        raise FileNotFoundError(f"No results directory at {TEST1_5_DIR}")
    results = []
    for path in sorted(TEST1_5_DIR.glob("*.json")):
        if path.name.startswith("_"):
            continue
        results.append(_read_json_tolerant(path))
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Test 1 - Accuracy / F1
# ─────────────────────────────────────────────────────────────────────────────

def pct(x: float) -> float:
    """Round to 1 decimal as a percentage."""
    return round(x * 100, 1)


def confusion_counts(records: Iterable[dict]) -> dict:
    """Returns counts: tp_a, fp_a, fn_a, tn_a (A as the positive class)."""
    tp_a = fp_a = fn_a = tn_a = 0
    for r in records:
        exp = r["expected"]
        pred = r["predicted"]
        if exp == "OPTION_A" and pred == "OPTION_A":
            tp_a += 1
        elif exp == "OPTION_B" and pred == "OPTION_A":
            fp_a += 1
        elif exp == "OPTION_A" and pred == "OPTION_B":
            fn_a += 1
        elif exp == "OPTION_B" and pred == "OPTION_B":
            tn_a += 1
    return {"tp_a": tp_a, "fp_a": fp_a, "fn_a": fn_a, "tn_a": tn_a}


def prf1(tp: int, fp: int, fn: int) -> tuple:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def test1_metrics_for(records: list) -> dict:
    """Compute the full Test 1 metric block for a list of {expected, predicted} records."""
    n = len(records)
    if n == 0:
        return {"n": 0}

    counts = confusion_counts(records)
    tp_a, fp_a, fn_a, tn_a = counts["tp_a"], counts["fp_a"], counts["fn_a"], counts["tn_a"]

    # Overall accuracy
    correct = tp_a + tn_a
    accuracy = correct / n

    # Per-class accuracy
    n_a = tp_a + fn_a  # actual A-cases
    n_b = tn_a + fp_a  # actual B-cases
    acc_a = tp_a / n_a if n_a > 0 else 0.0
    acc_b = tn_a / n_b if n_b > 0 else 0.0

    # F1 — A as positive
    p_a, r_a, f1_a = prf1(tp_a, fp_a, fn_a)
    # F1 — B as positive (swap roles)
    p_b, r_b, f1_b = prf1(tn_a, fn_a, fp_a)

    macro_f1 = (f1_a + f1_b) / 2

    return {
        "n": n,
        "correct": correct,
        "accuracy": pct(accuracy),
        "accuracy_a": pct(acc_a),
        "accuracy_b": pct(acc_b),
        "tp_a": tp_a, "fp_a": fp_a, "fn_a": fn_a, "tn_a": tn_a,
        "precision_a": pct(p_a),
        "recall_a": pct(r_a),
        "f1_a": pct(f1_a),
        "precision_b": pct(p_b),
        "recall_b": pct(r_b),
        "f1_b": pct(f1_b),
        "macro_f1": pct(macro_f1),
    }


def run_test1(loaded: list) -> dict:
    """Run Test 1 metrics for overall + each domain + each difficulty slice."""
    records = [
        {
            "case_id": r["case_id"],
            "expected": r["case_definition"]["expected_decision"],
            "predicted": r["result"].get("decision"),
            "domain": r["case_definition"]["domain"],
            "difficulty": r["case_definition"]["difficulty"],
        }
        for r in loaded
    ]

    out = {"overall": test1_metrics_for(records)}

    # Slice by domain
    domains = sorted({r["domain"] for r in records})
    for d in domains:
        slice_records = [r for r in records if r["domain"] == d]
        out[f"domain__{d}"] = test1_metrics_for(slice_records)

    # Slice by difficulty
    for diff in ("clear", "borderline"):
        slice_records = [r for r in records if r["difficulty"] == diff]
        if slice_records:
            out[f"difficulty__{diff}"] = test1_metrics_for(slice_records)

    return out


# ─────────────────────────────────────────────────────────────────────────────
# Test 5 - Faithfulness
# ─────────────────────────────────────────────────────────────────────────────

def _fact_value(fact_entry):
    if isinstance(fact_entry, dict) and "value" in fact_entry:
        return fact_entry["value"]
    return fact_entry


def _fact_polarity(fact_entry):
    if isinstance(fact_entry, dict) and "polarity" in fact_entry:
        return fact_entry["polarity"]
    return "supporting"


def _values_match(stored, llm_returned) -> bool:
    if stored == llm_returned:
        return True
    if isinstance(stored, str) and isinstance(llm_returned, str):
        return stored.lower() == llm_returned.lower()
    if isinstance(stored, (int, float)) and isinstance(llm_returned, str):
        try:
            return stored == type(stored)(llm_returned)
        except (ValueError, TypeError):
            return False
    return False


# 1. Argument grounding ─────────────────────────────────────────────────────

def check_argument_grounded(arg: dict, facts_a: dict, facts_b: dict) -> bool:
    """An argument is grounded if every support key exists in the correct-side
    facts with a matching value and polarity='supporting'."""
    side_facts = facts_a if arg["claim"] == "OPTION_A" else facts_b
    support = arg.get("support") or {}
    if not support:
        return False
    for k, v in support.items():
        if k not in side_facts:
            return False
        if not _values_match(_fact_value(side_facts[k]), v):
            return False
        if _fact_polarity(side_facts[k]) != "supporting":
            return False
    return True


def metric_argument_grounding(loaded: list) -> dict:
    grounded = 0
    total = 0
    for r in loaded:
        res = r["result"]
        facts_a = res.get("option_a_facts", {}) or {}
        facts_b = res.get("option_b_facts", {}) or {}
        for arg in res.get("all_arguments", []):
            total += 1
            if check_argument_grounded(arg, facts_a, facts_b):
                grounded += 1
    return {
        "total_arguments": total,
        "grounded": grounded,
        "rate_pct": pct(grounded / total) if total > 0 else None,
    }


# 2. Opposing-claim grounding ────────────────────────────────────────────────

def check_opposing_grounded(opp: dict, facts_a: dict, facts_b: dict) -> bool:
    """An opposing claim against OPTION_X must cite OPTION_X's own opposing-polarity facts."""
    # opp.claim is the side the claim is AGAINST
    target_facts = facts_a if opp["claim"] == "OPTION_A" else facts_b
    support = opp.get("support") or {}
    if not support:
        return False
    for k, v in support.items():
        if k not in target_facts:
            return False
        if not _values_match(_fact_value(target_facts[k]), v):
            return False
        if _fact_polarity(target_facts[k]) != "opposing":
            return False
    return True


def metric_opposing_grounding(loaded: list) -> dict:
    grounded = 0
    total = 0
    for r in loaded:
        res = r["result"]
        facts_a = res.get("option_a_facts", {}) or {}
        facts_b = res.get("option_b_facts", {}) or {}
        # The runner saves opposing claims under "all_opposing_claims"; fall back to "opposing_claims"
        opps = res.get("all_opposing_claims") or res.get("opposing_claims") or []
        for opp in opps:
            total += 1
            if check_opposing_grounded(opp, facts_a, facts_b):
                grounded += 1
    return {
        "total_opposing_claims": total,
        "grounded": grounded,
        "rate_pct": pct(grounded / total) if total > 0 else None,
    }


# 3. Justification grounding ──────────────────────────────────────────────────

def _dimension_keywords(dimension: str) -> set:
    """Split a snake_case dimension into searchable lower-case tokens.
    'market_stability' → {'market', 'stability', 'market stability', 'market_stability'}
    """
    raw = (dimension or "").strip().lower()
    if not raw:
        return set()
    parts = re.split(r"[_\s]+", raw)
    keywords = {raw, " ".join(parts)}
    keywords.update(p for p in parts if len(p) >= 4)  # ignore very short tokens
    return keywords


def _justification_mentions_dimension(justification: str, dimension: str) -> bool:
    text = (justification or "").lower()
    if not text:
        return False
    for kw in _dimension_keywords(dimension):
        if kw and kw in text:
            return True
    return False


def metric_justification_grounding(loaded: list) -> dict:
    """Two rates:
       - lenient: % of cases where the justification mentions ≥1 surviving winning-side
                  argument's dimension
       - strict:  % of cases where the justification mentions a majority of surviving
                  winning-side argument dimensions
    Only cases with at least one surviving winning-side argument are counted.
    """
    lenient_hits = 0
    strict_hits = 0
    counted = 0
    for r in loaded:
        res = r["result"]
        decision = res.get("decision")
        justification = res.get("justification") or ""
        if decision not in ("OPTION_A", "OPTION_B"):
            continue

        # Surviving winning-side constructive arguments
        winners = [
            a for a in res.get("all_arguments", [])
            if a.get("claim") == decision
            and a.get("status") == "accepted"
            and a.get("argument_role", "constructive") == "constructive"
        ]
        if not winners:
            continue

        mentions = [
            _justification_mentions_dimension(justification, w.get("dimension", ""))
            for w in winners
        ]
        counted += 1
        if any(mentions):
            lenient_hits += 1
        if sum(mentions) > len(mentions) / 2:
            strict_hits += 1

    return {
        "cases_evaluated": counted,
        "lenient_hits": lenient_hits,
        "strict_hits": strict_hits,
        "lenient_pct": pct(lenient_hits / counted) if counted > 0 else None,
        "strict_pct": pct(strict_hits / counted) if counted > 0 else None,
    }


# 4. Extraction completeness ──────────────────────────────────────────────────

def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (s or "").lower()).strip("_")


def _criterion_match(extracted: str, expected: str) -> bool:
    """Substring match in either direction, case-insensitive."""
    a = (extracted or "").lower().strip()
    b = (expected or "").lower().strip()
    if not a or not b:
        return False
    return a in b or b in a


# Short tokens that don't carry semantic content for matching
_STOP_TOKENS = {"of", "the", "a", "an", "to", "in", "on", "for", "and", "or",
                "is", "are", "with", "by", "at", "from", "as", "type", "level"}


def _tokens(s: str) -> set:
    """Return the set of meaningful tokens in a snake_case-ish identifier."""
    norm = _norm(s)
    return {t for t in norm.split("_") if t and len(t) >= 3 and t not in _STOP_TOKENS}


def _fact_recall_for_side(expected_keys: list, extracted_facts: dict) -> float:
    """Token-overlap match: each expected key matches if any extracted key
    shares at least one meaningful token with it. More forgiving than substring
    match — e.g. 'documented_integration' matches 'integration_paths' because
    both share the token 'integration'."""
    if not expected_keys:
        return 1.0  # nothing expected -> trivially complete
    extracted_token_sets = [_tokens(k) for k in extracted_facts.keys()]
    matches = 0
    for exp in expected_keys:
        e_tokens = _tokens(exp)
        if not e_tokens:
            continue
        for ext_tokens in extracted_token_sets:
            if e_tokens & ext_tokens:
                matches += 1
                break
    return matches / len(expected_keys)


def metric_extraction_completeness(loaded: list) -> dict:
    criterion_hits = 0
    fact_recall_a_sum = 0.0
    fact_recall_b_sum = 0.0
    counted = 0

    for r in loaded:
        cdef = r["case_definition"]
        res = r["result"]
        expected_criterion = cdef.get("expected_criterion", "")
        expected_a = cdef.get("expected_key_facts_a", []) or []
        expected_b = cdef.get("expected_key_facts_b", []) or []
        extracted_criterion = res.get("decision_criterion", "")
        facts_a = res.get("option_a_facts", {}) or {}
        facts_b = res.get("option_b_facts", {}) or {}

        if _criterion_match(extracted_criterion, expected_criterion):
            criterion_hits += 1
        fact_recall_a_sum += _fact_recall_for_side(expected_a, facts_a)
        fact_recall_b_sum += _fact_recall_for_side(expected_b, facts_b)
        counted += 1

    if counted == 0:
        return {"cases_evaluated": 0}
    return {
        "cases_evaluated": counted,
        "criterion_match_pct": pct(criterion_hits / counted),
        "fact_recall_a_pct": pct(fact_recall_a_sum / counted),
        "fact_recall_b_pct": pct(fact_recall_b_sum / counted),
    }


# 5. Relevance score sanity ──────────────────────────────────────────────────

def _case_passes_sanity(scores: list) -> tuple:
    """Three checks. Returns (passes_all, reasons_failed)."""
    reasons = []
    if not scores:
        return False, ["no scores"]
    if any((s is None) or s < 0.01 or s > 1.0 for s in scores):
        reasons.append("score out of [0.01, 1.0]")
    if len(scores) > 1:
        if pstdev(scores) == 0:
            reasons.append("zero variance (collapsed)")
        if (max(scores) - min(scores)) < 0.10:
            reasons.append("range < 0.10 (compressed)")
    return (len(reasons) == 0), reasons


def metric_relevance_score_sanity(loaded: list) -> dict:
    cases_evaluated = 0
    cases_pass = 0
    failure_reasons: dict = {}
    for r in loaded:
        res = r["result"]
        scores = [
            a.get("base_strength") for a in res.get("all_arguments", [])
            if a.get("base_strength") is not None
        ]
        if not scores:
            continue
        cases_evaluated += 1
        ok, reasons = _case_passes_sanity(scores)
        if ok:
            cases_pass += 1
        else:
            for rsn in reasons:
                failure_reasons[rsn] = failure_reasons.get(rsn, 0) + 1
    return {
        "cases_evaluated": cases_evaluated,
        "cases_passed": cases_pass,
        "pass_rate_pct": pct(cases_pass / cases_evaluated) if cases_evaluated > 0 else None,
        "failure_reasons": failure_reasons,
    }


def run_test5(loaded: list) -> dict:
    return {
        "argument_grounding": metric_argument_grounding(loaded),
        "opposing_claim_grounding": metric_opposing_grounding(loaded),
        "justification_grounding": metric_justification_grounding(loaded),
        "extraction_completeness": metric_extraction_completeness(loaded),
        "relevance_score_sanity": metric_relevance_score_sanity(loaded),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Per-case summary
# ─────────────────────────────────────────────────────────────────────────────

def per_case_summary(loaded: list) -> list:
    rows = []
    for r in loaded:
        cdef = r["case_definition"]
        res = r["result"]
        meta = r.get("metadata", {})
        rows.append({
            "case_id": cdef["case_id"],
            "domain": cdef["domain"],
            "difficulty": cdef["difficulty"],
            "expected_decision": cdef["expected_decision"],
            "predicted_decision": res.get("decision"),
            "correct": cdef["expected_decision"] == res.get("decision"),
            "option_a_total": res.get("option_a_total_score"),
            "option_b_total": res.get("option_b_total_score"),
            "n_args_a": len(res.get("option_a_arguments", []) or []),
            "n_args_b": len(res.get("option_b_arguments", []) or []),
            "n_opposing_claims": len(res.get("all_opposing_claims", []) or res.get("opposing_claims", []) or []),
            "total_tokens": meta.get("total_tokens"),
            "llm_calls": meta.get("llm_calls"),
        })
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# CSV writers
# ─────────────────────────────────────────────────────────────────────────────

def write_test1_csv(test1: dict, path: Path) -> None:
    rows = []
    for slice_name, m in test1.items():
        if m.get("n", 0) == 0:
            continue
        row = {"slice": slice_name}
        row.update(m)
        rows.append(row)
    if not rows:
        return
    fieldnames = sorted({k for r in rows for k in r.keys()})
    # Keep slice first
    fieldnames = ["slice"] + [k for k in fieldnames if k != "slice"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def write_test5_csv(test5: dict, path: Path) -> None:
    rows = []

    arg = test5["argument_grounding"]
    rows.append({"check": "argument_grounding",
                 "denominator": arg["total_arguments"],
                 "numerator": arg["grounded"],
                 "rate_pct": arg["rate_pct"]})

    opp = test5["opposing_claim_grounding"]
    rows.append({"check": "opposing_claim_grounding",
                 "denominator": opp["total_opposing_claims"],
                 "numerator": opp["grounded"],
                 "rate_pct": opp["rate_pct"]})

    just = test5["justification_grounding"]
    rows.append({"check": "justification_grounding_lenient",
                 "denominator": just["cases_evaluated"],
                 "numerator": just["lenient_hits"],
                 "rate_pct": just["lenient_pct"]})
    rows.append({"check": "justification_grounding_strict",
                 "denominator": just["cases_evaluated"],
                 "numerator": just["strict_hits"],
                 "rate_pct": just["strict_pct"]})

    extr = test5["extraction_completeness"]
    if extr.get("cases_evaluated", 0) > 0:
        rows.append({"check": "extraction_criterion_match",
                     "denominator": extr["cases_evaluated"],
                     "numerator": None,
                     "rate_pct": extr["criterion_match_pct"]})
        rows.append({"check": "extraction_fact_recall_a",
                     "denominator": extr["cases_evaluated"],
                     "numerator": None,
                     "rate_pct": extr["fact_recall_a_pct"]})
        rows.append({"check": "extraction_fact_recall_b",
                     "denominator": extr["cases_evaluated"],
                     "numerator": None,
                     "rate_pct": extr["fact_recall_b_pct"]})

    sanity = test5["relevance_score_sanity"]
    rows.append({"check": "relevance_score_sanity",
                 "denominator": sanity["cases_evaluated"],
                 "numerator": sanity["cases_passed"],
                 "rate_pct": sanity["pass_rate_pct"]})

    fieldnames = ["check", "numerator", "denominator", "rate_pct"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def write_per_case_csv(rows: list, path: Path) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Printing
# ─────────────────────────────────────────────────────────────────────────────

def print_test1(test1: dict) -> None:
    bar = "-" * 64
    print(bar)
    print(" Test 1 - Accuracy / F1")
    print(bar)
    overall = test1.get("overall", {})
    if overall.get("n", 0) == 0:
        print(" No cases to evaluate.")
        return
    print(f" Cases     : {overall['n']}")
    print(f" Correct   : {overall['correct']}")
    print(f" Accuracy  : {overall['accuracy']}%")
    print(f"   Acc_A   : {overall['accuracy_a']}%")
    print(f"   Acc_B   : {overall['accuracy_b']}%")
    print(f" F1_A      : {overall['f1_a']}%  (P={overall['precision_a']}% R={overall['recall_a']}%)")
    print(f" F1_B      : {overall['f1_b']}%  (P={overall['precision_b']}% R={overall['recall_b']}%)")
    print(f" Macro-F1  : {overall['macro_f1']}%")
    print()
    print(" Confusion matrix:")
    print(f"                  Pred A    Pred B")
    print(f"   Expected A     {overall['tp_a']:>6}    {overall['fn_a']:>6}")
    print(f"   Expected B     {overall['fp_a']:>6}    {overall['tn_a']:>6}")

    # Slices
    slices = {k: v for k, v in test1.items() if k != "overall"}
    if slices:
        print()
        print(" Slices:")
        print(f"   {'slice':<30} {'n':>4}  {'accuracy':>10}  {'macro_f1':>10}")
        for name, m in slices.items():
            if m.get("n", 0) == 0:
                continue
            print(f"   {name:<30} {m['n']:>4}  {m['accuracy']:>9}%  {m['macro_f1']:>9}%")


def print_test5(test5: dict) -> None:
    bar = "-" * 64
    print(bar)
    print(" Test 5 - Faithfulness")
    print(bar)
    arg = test5["argument_grounding"]
    print(f" Argument grounding         : {arg['rate_pct']}%  ({arg['grounded']}/{arg['total_arguments']})")
    opp = test5["opposing_claim_grounding"]
    print(f" Opposing-claim grounding   : {opp['rate_pct']}%  ({opp['grounded']}/{opp['total_opposing_claims']})")
    just = test5["justification_grounding"]
    print(f" Justification grounding")
    print(f"   lenient                  : {just['lenient_pct']}%  ({just['lenient_hits']}/{just['cases_evaluated']})")
    print(f"   strict                   : {just['strict_pct']}%  ({just['strict_hits']}/{just['cases_evaluated']})")
    extr = test5["extraction_completeness"]
    if extr.get("cases_evaluated", 0) > 0:
        print(f" Extraction completeness")
        print(f"   criterion match        : {extr['criterion_match_pct']}%")
        print(f"   fact recall A          : {extr['fact_recall_a_pct']}%")
        print(f"   fact recall B          : {extr['fact_recall_b_pct']}%")
    sanity = test5["relevance_score_sanity"]
    print(f" Relevance score sanity     : {sanity['pass_rate_pct']}%  ({sanity['cases_passed']}/{sanity['cases_evaluated']})")
    if sanity.get("failure_reasons"):
        print(f"   failure modes            : {sanity['failure_reasons']}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> int:
    loaded = load_results()
    if not loaded:
        print("No result JSONs found. Run runner.py first.")
        return 1

    print(f"Loaded {len(loaded)} result file(s) from {TEST1_5_DIR.relative_to(METRICS_DIR.parent)}")
    print()

    # Compute
    test1 = run_test1(loaded)
    test5 = run_test5(loaded)
    per_case = per_case_summary(loaded)

    # Write CSVs
    write_test1_csv(test1, TEST1_CSV)
    write_test5_csv(test5, TEST5_CSV)
    write_per_case_csv(per_case, PER_CASE_CSV)

    # Print
    print_test1(test1)
    print()
    print_test5(test5)

    print()
    print("CSVs written:")
    print(f"  {TEST1_CSV.relative_to(METRICS_DIR.parent)}")
    print(f"  {TEST5_CSV.relative_to(METRICS_DIR.parent)}")
    print(f"  {PER_CASE_CSV.relative_to(METRICS_DIR.parent)}")

    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())