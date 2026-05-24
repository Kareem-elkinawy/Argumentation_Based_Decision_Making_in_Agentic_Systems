"""
Test 3 — Noise / robustness runner.

For each case in the dataset, generates four perturbed variants and runs the
pipeline on each. Per perturbation type, we measure flip rate (vs the clean
verdict from Test 1) and accuracy vs the labeled ground truth.

Perturbation types (see noise_perturbations.py):
  paraphrase   - LLM rewrite preserving facts (adds 1 LLM call per case to generate)
  distractor   - Append 2-3 unrelated sentences (no LLM)
  typos        - Char-level noise + casing flips, seeded (no LLM)
  reorder      - Shuffle sentence order, criterion stays in place (no LLM)

For paraphrase specifically: the paraphrase LLM call is tracked in token usage
alongside the pipeline run.

Results saved to evaluation/results/test3/<perturbation>/<case_id>.json. The
saved JSON includes the perturbed input_text so we can inspect what was used.

Usage:
    C:\Python313\python.exe evaluation/runner_noise.py                              # all 4 perturbations x 40 cases
    C:\Python313\python.exe evaluation/runner_noise.py --perturb paraphrase         # one perturbation only
    C:\Python313\python.exe evaluation/runner_noise.py --perturb typos --limit 3
    C:\Python313\python.exe evaluation/runner_noise.py --sleep 120
    C:\Python313\python.exe evaluation/runner_noise.py --force
"""

import argparse
import json
import sys
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from main import make_initial_state                                # noqa: E402
from graph import app                                              # noqa: E402
from langchain_core.callbacks import BaseCallbackHandler           # noqa: E402

# Local import — same evaluation/ package
sys.path.insert(0, str(Path(__file__).resolve().parent))
from noise_perturbations import apply_perturbation, PERTURBATION_TYPES, assigned_perturbation   # noqa: E402


RUNNER_DIR = Path(__file__).resolve().parent
RESULTS_ROOT = RUNNER_DIR / "results" / "test3"
DATASET_PATH = PROJECT_ROOT / "test_cases" / "dataset.json"

DEFAULT_SLEEP = 150
TPD_LIMIT = 500_000
BACKOFF_SCHEDULE = [30, 60, 120, 240]


class TokenTracker(BaseCallbackHandler):
    def __init__(self) -> None:
        self.input_tokens = 0
        self.output_tokens = 0
        self.calls = 0

    def on_llm_end(self, response, **kwargs) -> None:
        captured = False
        for gen_list in getattr(response, "generations", []):
            for gen in gen_list:
                msg = getattr(gen, "message", None)
                um = getattr(msg, "usage_metadata", None) if msg else None
                if um:
                    self.input_tokens += um.get("input_tokens", 0) or 0
                    self.output_tokens += um.get("output_tokens", 0) or 0
                    captured = True
        if not captured and getattr(response, "llm_output", None):
            usage = response.llm_output.get("token_usage", {}) or {}
            self.input_tokens += usage.get("prompt_tokens", 0) or 0
            self.output_tokens += usage.get("completion_tokens", 0) or 0
        self.calls += 1

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


def serialize(obj: Any) -> Any:
    if is_dataclass(obj):
        return {k: serialize(v) for k, v in asdict(obj).items()}
    if isinstance(obj, (list, tuple)):
        return [serialize(x) for x in obj]
    if isinstance(obj, dict):
        return {k: serialize(v) for k, v in obj.items()}
    return obj


def case_cached(perturbation: str, case_id: str) -> bool:
    return (RESULTS_ROOT / perturbation / f"{case_id}.json").exists()


def save_result(perturbation: str, case_def: dict, perturbed_text: str,
                result: dict, tracker: TokenTracker) -> None:
    out_dir = RESULTS_ROOT / perturbation
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "case_id": case_def["case_id"],
        "perturbation": perturbation,
        "case_definition": case_def,
        "perturbed_input_text": perturbed_text,
        "result": serialize(result),
        "metadata": {
            "input_tokens": tracker.input_tokens,
            "output_tokens": tracker.output_tokens,
            "total_tokens": tracker.total_tokens,
            "llm_calls": tracker.calls,
        },
    }
    (out_dir / f"{case_def['case_id']}.json").write_text(
        json.dumps(payload, indent=2, default=str, ensure_ascii=False),
        encoding="utf-8",
    )


def log_failure(perturbation: str, case_id: str, error: str) -> None:
    log_path = RESULTS_ROOT / perturbation / "_failed.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    data = {}
    if log_path.exists():
        try:
            data = json.loads(log_path.read_text())
        except json.JSONDecodeError:
            data = {}
    data[case_id] = error
    log_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def run_one_perturbed(case_def: dict, perturbation: str) -> tuple:
    """Generate perturbation, run pipeline. Returns (perturbed_text, result, tracker)."""
    tracker = TokenTracker()
    # Generate perturbation. If paraphrase, the LLM call routes its tokens through tracker too.
    callbacks = [tracker] if perturbation == "paraphrase" else None
    perturbed_text = apply_perturbation(
        perturbation=perturbation,
        input_text=case_def["input_text"],
        case_id=case_def["case_id"],
        callbacks=callbacks,
    )

    initial_state = make_initial_state(perturbed_text)
    last_err = None
    for attempt in range(len(BACKOFF_SCHEDULE) + 1):
        try:
            result = app.invoke(initial_state, config={"callbacks": [tracker]})
            return perturbed_text, result, tracker
        except Exception as e:
            err = str(e).lower()
            rate = ("rate" in err or "429" in err or "too many requests" in err
                    or "tokens per minute" in err)
            if not rate:
                raise
            if attempt == len(BACKOFF_SCHEDULE):
                raise
            wait = BACKOFF_SCHEDULE[attempt]
            print(f"    [rate limit] backing off {wait}s (attempt {attempt + 1}/{len(BACKOFF_SCHEDULE)})...")
            time.sleep(wait)
            last_err = e
    raise last_err


def run_perturbation_pass(perturbation: str, cases: list, sleep_seconds: int,
                          force: bool, session_tokens_budget: int) -> dict:
    bar = "-" * 64
    print()
    print(bar)
    print(f" PERTURBATION: {perturbation}")
    print(f" Results path: {(RESULTS_ROOT / perturbation).relative_to(PROJECT_ROOT)}")
    print(bar)

    session_tokens = 0
    ran = correct = skipped = failed = 0

    for i, case in enumerate(cases, start=1):
        cid = case["case_id"]
        label = case["expected_decision"]
        prefix = f"  [{i:>2}/{len(cases)}] {cid:<10}"

        if not force and case_cached(perturbation, cid):
            print(f"{prefix} cached, skipping")
            skipped += 1
            continue

        if session_tokens >= session_tokens_budget:
            print(f"  [stopping] TPD budget reached: {session_tokens:,} / {session_tokens_budget:,}")
            break

        try:
            perturbed_text, result, tracker = run_one_perturbed(case, perturbation)
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            print(f"{prefix} FAILED -- {err}")
            log_failure(perturbation, cid, err)
            failed += 1
            if i < len(cases):
                time.sleep(sleep_seconds)
            continue

        predicted = result.get("decision")
        ok = predicted == label
        if ok:
            correct += 1
        save_result(perturbation, case, perturbed_text, result, tracker)
        session_tokens += tracker.total_tokens
        ran += 1

        mark = "OK" if ok else "X "
        print(f"{prefix} {mark} {predicted} (expected: {label}) | "
              f"{tracker.total_tokens:,} tokens ({tracker.calls} calls) | "
              f"this-perturb session: {session_tokens:,}")

        if i < len(cases):
            time.sleep(sleep_seconds)

    return {
        "perturbation": perturbation,
        "ran": ran, "correct": correct, "skipped": skipped, "failed": failed,
        "tokens": session_tokens,
        "accuracy_pct": round(correct / ran * 100, 1) if ran > 0 else None,
    }


def run_combined_pass(cases: list, sleep_seconds: int, force: bool,
                      session_tokens_budget: int) -> dict:
    """Combined mode: each case gets ONE perturbation, assigned round-robin.
    All 40 cases (n=10 per perturbation) run in a single pass."""
    bar = "-" * 64
    print()
    print(bar)
    print(" COMBINED MODE - one perturbation per case, round-robin assignment")
    print(bar)

    session_tokens = 0
    per_perturb = {p: {"ran": 0, "correct": 0, "skipped": 0, "failed": 0, "tokens": 0}
                   for p in PERTURBATION_TYPES}

    for i, case in enumerate(cases):
        cid = case["case_id"]
        label = case["expected_decision"]
        perturbation = assigned_perturbation(i)
        prefix = f"  [{i + 1:>2}/{len(cases)}] {cid:<10} [{perturbation:<10}]"

        if not force and case_cached(perturbation, cid):
            print(f"{prefix} cached, skipping")
            per_perturb[perturbation]["skipped"] += 1
            continue

        if session_tokens >= session_tokens_budget:
            print(f"  [stopping] TPD budget reached: {session_tokens:,} / {session_tokens_budget:,}")
            break

        try:
            perturbed_text, result, tracker = run_one_perturbed(case, perturbation)
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            print(f"{prefix} FAILED -- {err}")
            log_failure(perturbation, cid, err)
            per_perturb[perturbation]["failed"] += 1
            if i < len(cases) - 1:
                time.sleep(sleep_seconds)
            continue

        predicted = result.get("decision")
        ok = predicted == label
        if ok:
            per_perturb[perturbation]["correct"] += 1
        save_result(perturbation, case, perturbed_text, result, tracker)
        session_tokens += tracker.total_tokens
        per_perturb[perturbation]["ran"] += 1
        per_perturb[perturbation]["tokens"] += tracker.total_tokens

        mark = "OK" if ok else "X "
        print(f"{prefix} {mark} {predicted} (expected: {label}) | "
              f"{tracker.total_tokens:,} tokens ({tracker.calls} calls) | "
              f"session: {session_tokens:,}")

        if i < len(cases) - 1:
            time.sleep(sleep_seconds)

    # Per-perturbation summaries
    summaries = []
    for p in PERTURBATION_TYPES:
        s = per_perturb[p]
        s["perturbation"] = p
        s["accuracy_pct"] = round(s["correct"] / s["ran"] * 100, 1) if s["ran"] > 0 else None
        summaries.append(s)
    return {"per_perturbation": summaries, "total_tokens": session_tokens}


def main() -> int:
    parser = argparse.ArgumentParser(description="Test 3 - noise / robustness runner.")
    parser.add_argument("--combined", action="store_true",
                        help="One perturbation per case (round-robin). 40 runs total. "
                             "Each perturbation tested on 10 cases.")
    parser.add_argument("--perturb", choices=PERTURBATION_TYPES, default=None,
                        help="Run a single perturbation type across all cases. Omit + no "
                             "--combined to run all four perturbations across all cases (160 runs).")
    parser.add_argument("--limit", type=int, default=None,
                        help="Only run the first N cases.")
    parser.add_argument("--sleep", type=int, default=DEFAULT_SLEEP,
                        help=f"Inter-case sleep seconds (default {DEFAULT_SLEEP}).")
    parser.add_argument("--force", action="store_true",
                        help="Re-run cases even if cached.")
    args = parser.parse_args()

    with open(DATASET_PATH, encoding="utf-8") as f:
        ds = json.load(f)
    cases = ds["cases"]
    if args.limit is not None:
        cases = cases[: args.limit]

    bar = "-" * 64
    print(bar)
    print(f" Test 3 - Noise runner")
    print(f" Mode                   : {'combined' if args.combined else 'per-perturbation'}")
    print(f" Cases (loaded)         : {len(cases)}")
    print(f" Inter-case sleep       : {args.sleep}s")
    print(f" TPD ceiling            : {TPD_LIMIT:,}")
    print(bar)

    # Combined mode: one pass, round-robin
    if args.combined:
        result = run_combined_pass(
            cases=cases,
            sleep_seconds=args.sleep,
            force=args.force,
            session_tokens_budget=TPD_LIMIT,
        )
        print()
        print(bar)
        print(" Per-perturbation summary (combined mode, n=10 per perturbation)")
        print(bar)
        print(f"  {'perturbation':<14} {'ran':>4} {'correct':>8} {'acc':>7}  {'tokens':>10}")
        for s in result["per_perturbation"]:
            acc_str = f"{s['accuracy_pct']:.1f}%" if s["accuracy_pct"] is not None else "  n/a "
            print(f"  {s['perturbation']:<14} {s['ran']:>4} {s['correct']:>8} {acc_str:>7}  {s['tokens']:>10,}")
        print(f"  total tokens: {result['total_tokens']:,} / {TPD_LIMIT:,}")
        return 0

    # Per-perturbation mode (original behavior)
    perturbations = [args.perturb] if args.perturb else list(PERTURBATION_TYPES)
    print(f" Perturbations to run   : {perturbations}")
    cumulative_tokens = 0
    summaries = []

    for p in perturbations:
        remaining_budget = max(0, TPD_LIMIT - cumulative_tokens)
        if remaining_budget == 0:
            print(f"\n[stopping] TPD exhausted before starting '{p}'. Resume tomorrow.")
            break
        summary = run_perturbation_pass(
            perturbation=p,
            cases=cases,
            sleep_seconds=args.sleep,
            force=args.force,
            session_tokens_budget=remaining_budget,
        )
        summaries.append(summary)
        cumulative_tokens += summary["tokens"]
        if cumulative_tokens >= TPD_LIMIT:
            print(f"\n[stopping] TPD limit hit: {cumulative_tokens:,} / {TPD_LIMIT:,}.")
            break

    print()
    print(bar)
    print(" Summary across perturbations")
    print(bar)
    print(f"  {'perturbation':<14} {'ran':>4} {'correct':>8} {'acc':>7}  {'tokens':>10}")
    for s in summaries:
        acc_str = f"{s['accuracy_pct']:.1f}%" if s["accuracy_pct"] is not None else "  n/a "
        print(f"  {s['perturbation']:<14} {s['ran']:>4} {s['correct']:>8} {acc_str:>7}  {s['tokens']:>10,}")
    print(f"  total tokens: {cumulative_tokens:,} / {TPD_LIMIT:,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())