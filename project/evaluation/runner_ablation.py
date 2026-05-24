"""
Test 4 — Per-agent ablation runner.

Runs the full 40-case dataset with one agent neutralized per pass. Six
ablations + the baseline (which reuses Test 1+5's results) = 7 configurations.

Each ablation is activated by setting the ABLATE environment variable before
invoking the pipeline. The agent files check os.getenv("ABLATE") at function
entry and return an identity output if matched.

  ABLATE values handled by agents:
    extractor      -> returns empty extraction (downstream sees no facts)
    advocate_a     -> returns {"option_a_arguments": []}
    advocate_b     -> returns {"option_b_arguments": []}
    critic_a       -> returns {"opposing_claims": []}
    critic_b       -> returns {"opposing_claims": []}
    judge          -> bypasses all computation, returns decision = "UNDECIDED" (0% accuracy)

Results are saved to evaluation/results/test4/<ablation>/<case_id>.json so each
ablation's outputs sit in its own folder. The baseline ('none') is NOT re-run by
this script — use Test 1+5's results from evaluation/results/test1_5/.

Usage:
    C:\Python313\python.exe evaluation/runner_ablation.py                          # all 6 ablations, all 40 cases
    C:\Python313\python.exe evaluation/runner_ablation.py --ablate critic_a        # just one ablation
    C:\Python313\python.exe evaluation/runner_ablation.py --ablate judge --limit 3 # one ablation, first 3 cases
    C:\Python313\python.exe evaluation/runner_ablation.py --sleep 120              # custom inter-case sleep
    C:\Python313\python.exe evaluation/runner_ablation.py --force                  # ignore cache
"""

import argparse
import json
import os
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


RUNNER_DIR = Path(__file__).resolve().parent
RESULTS_ROOT = RUNNER_DIR / "results" / "test4"
DATASET_PATH = PROJECT_ROOT / "test_cases" / "dataset.json"

DEFAULT_SLEEP = 150
TPD_LIMIT = 500_000
TPD_WARN_THRESHOLD = 0.80
BACKOFF_SCHEDULE = [30, 60, 120, 240]

ABLATIONS = ["extractor", "advocate_a", "advocate_b", "critic_a", "critic_b", "judge"]


# ─────────────────────────────────────────────────────────────────────────────
# Token tracking (same shape as runner.py)
# ─────────────────────────────────────────────────────────────────────────────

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


def load_dataset() -> dict:
    with open(DATASET_PATH, encoding="utf-8") as f:
        return json.load(f)


def case_cached(ablation: str, case_id: str) -> bool:
    return (RESULTS_ROOT / ablation / f"{case_id}.json").exists()


def save_result(ablation: str, case_def: dict, result: dict, tracker: TokenTracker) -> None:
    out_dir = RESULTS_ROOT / ablation
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "case_id": case_def["case_id"],
        "ablation": ablation,
        "case_definition": case_def,
        "result": serialize(result),
        "metadata": {
            "input_tokens": tracker.input_tokens,
            "output_tokens": tracker.output_tokens,
            "total_tokens": tracker.total_tokens,
            "llm_calls": tracker.calls,
        },
    }
    (out_dir / f"{case_def['case_id']}.json").write_text(
        json.dumps(payload, indent=2, default=str, ensure_ascii=False)
    )


def log_failure(ablation: str, case_id: str, error: str) -> None:
    log_path = RESULTS_ROOT / ablation / "_failed.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    data = {}
    if log_path.exists():
        try:
            data = json.loads(log_path.read_text())
        except json.JSONDecodeError:
            data = {}
    data[case_id] = error
    log_path.write_text(json.dumps(data, indent=2))


def run_one_case(case_def: dict) -> tuple:
    initial_state = make_initial_state(case_def["input_text"])
    tracker = TokenTracker()
    last_err = None
    for attempt in range(len(BACKOFF_SCHEDULE) + 1):
        try:
            result = app.invoke(initial_state, config={"callbacks": [tracker]})
            return result, tracker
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


def run_ablation_pass(ablation: str, cases: list, sleep_seconds: int,
                      force: bool, session_tokens_budget: int) -> dict:
    """Run all `cases` under one ablation. Returns summary stats and tokens used."""
    print()
    bar = "-" * 64
    print(bar)
    print(f" ABLATION: {ablation}")
    print(f" Results path: {(RESULTS_ROOT / ablation).relative_to(PROJECT_ROOT)}")
    print(bar)

    os.environ["ABLATE"] = ablation
    try:
        session_tokens = 0
        ran = correct = skipped = failed = 0

        for i, case in enumerate(cases, start=1):
            cid = case["case_id"]
            label = case["expected_decision"]
            prefix = f"  [{i:>2}/{len(cases)}] {cid:<10}"

            if not force and case_cached(ablation, cid):
                print(f"{prefix} cached, skipping")
                skipped += 1
                continue

            if session_tokens >= session_tokens_budget:
                print(f"  [stopping] TPD budget reached: {session_tokens:,} / {session_tokens_budget:,}")
                break

            try:
                result, tracker = run_one_case(case)
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
                print(f"{prefix} FAILED -- {err}")
                log_failure(ablation, cid, err)
                failed += 1
                if i < len(cases):
                    time.sleep(sleep_seconds)
                continue

            predicted = result.get("decision")
            ok = predicted == label
            if ok:
                correct += 1
            save_result(ablation, case, result, tracker)
            session_tokens += tracker.total_tokens
            ran += 1

            mark = "OK" if ok else "X "
            print(f"{prefix} {mark} {predicted} (expected: {label}) | "
                  f"{tracker.total_tokens:,} tokens ({tracker.calls} calls) | "
                  f"this-ablation session: {session_tokens:,}")

            if i < len(cases):
                time.sleep(sleep_seconds)
    finally:
        os.environ.pop("ABLATE", None)

    return {
        "ablation": ablation,
        "ran": ran, "correct": correct, "skipped": skipped, "failed": failed,
        "tokens": session_tokens,
        "accuracy_pct": round(correct / ran * 100, 1) if ran > 0 else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run per-agent ablations over the labeled dataset.")
    parser.add_argument("--ablate", choices=ABLATIONS, default=None,
                        help="Run a single ablation. Omit to run all six.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Only run the first N cases.")
    parser.add_argument("--sleep", type=int, default=DEFAULT_SLEEP,
                        help=f"Inter-case sleep seconds (default {DEFAULT_SLEEP}).")
    parser.add_argument("--force", action="store_true",
                        help="Re-run cases even if cached.")
    args = parser.parse_args()

    ds = load_dataset()
    cases = ds["cases"]
    if args.limit is not None:
        cases = cases[: args.limit]

    ablations_to_run = [args.ablate] if args.ablate else ABLATIONS
    bar = "-" * 64
    print(bar)
    print(f" Test 4 - Per-agent ablation runner")
    print(f" Cases per ablation : {len(cases)}")
    print(f" Ablations to run   : {ablations_to_run}")
    print(f" Inter-case sleep   : {args.sleep}s")
    print(f" TPD ceiling        : {TPD_LIMIT:,} tokens (free tier)")
    print(bar)

    cumulative_tokens = 0
    summaries = []

    for ablation in ablations_to_run:
        remaining_budget = max(0, TPD_LIMIT - cumulative_tokens)
        if remaining_budget == 0:
            print(f"\n[stopping] TPD exhausted before starting ablation '{ablation}'. Resume tomorrow.")
            break
        summary = run_ablation_pass(
            ablation=ablation,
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
    print(" Summary across ablations")
    print(bar)
    print(f"  {'ablation':<14} {'ran':>4} {'correct':>8} {'acc':>7}  {'tokens':>10}")
    for s in summaries:
        acc_str = f"{s['accuracy_pct']:.1f}%" if s["accuracy_pct"] is not None else "  n/a "
        print(f"  {s['ablation']:<14} {s['ran']:>4} {s['correct']:>8} {acc_str:>7}  {s['tokens']:>10,}")
    print(f"  total tokens: {cumulative_tokens:,} / {TPD_LIMIT:,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())