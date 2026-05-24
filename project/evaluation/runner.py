"""
Test 1 + Test 5 runner.

Runs the LangGraph argumentation pipeline on every case in the labeled dataset
and saves the complete result to disk for downstream metric computation.

One pipeline run per case produces all the data both Test 1 (verdict accuracy)
and Test 5 (faithfulness) need — they read the same JSONs later.

Respects Groq free-tier limits for llama-3.1-8b-instant:
  - TPM 6,000   → 150s inter-case sleep (configurable via --sleep)
  - TPD 500,000 → session token tracking; stops gracefully at 100%
  - 429 errors  → exponential backoff (30 / 60 / 120 / 240 s)

Resumable: each case writes results/test1_5/{case_id}.json. On restart, cases
with an existing JSON are skipped. Use --force to override.

Usage:
    C:\Python313\python.exe evaluation/runner.py                  # run all 40 cases
    C:\Python313\python.exe evaluation/runner.py --limit 3        # run only the first 3
    C:\Python313\python.exe evaluation/runner.py --sleep 120      # custom inter-case gap
    C:\Python313\python.exe evaluation/runner.py --force          # ignore cache, re-run all
"""

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

# Allow imports from the project root (one level up from evaluation/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from main import make_initial_state                                # noqa: E402
from graph import app                                              # noqa: E402
from langchain_core.callbacks import BaseCallbackHandler           # noqa: E402


# ─────────────────────────────────────────────────────────────────────────────
# Paths and limits
# ─────────────────────────────────────────────────────────────────────────────

RUNNER_DIR = Path(__file__).resolve().parent
RESULTS_DIR = RUNNER_DIR / "results" / "test1_5"
DATASET_PATH = PROJECT_ROOT / "test_cases" / "dataset.json"
FAILED_LOG = RESULTS_DIR / "_failed.json"

DEFAULT_SLEEP_SECONDS = 150
TPD_LIMIT = 500_000
TPD_WARN_THRESHOLD = 0.80  # warn at 80% of TPD

# Exponential backoff schedule on 429 / rate-limit errors
BACKOFF_SCHEDULE = [30, 60, 120, 240]


# ─────────────────────────────────────────────────────────────────────────────
# Token-tracking callback — captures per-call token usage from Groq responses
# ─────────────────────────────────────────────────────────────────────────────

class TokenTracker(BaseCallbackHandler):
    """LangChain callback that aggregates token usage across one pipeline run."""

    def __init__(self) -> None:
        self.input_tokens = 0
        self.output_tokens = 0
        self.calls = 0

    def on_llm_end(self, response, **kwargs) -> None:
        captured = False

        # Modern LangChain: usage_metadata on each AIMessage in response.generations
        for gen_list in getattr(response, "generations", []):
            for gen in gen_list:
                msg = getattr(gen, "message", None)
                um = getattr(msg, "usage_metadata", None) if msg else None
                if um:
                    self.input_tokens += um.get("input_tokens", 0) or 0
                    self.output_tokens += um.get("output_tokens", 0) or 0
                    captured = True

        # Fallback: token_usage on response.llm_output (legacy schema)
        if not captured and getattr(response, "llm_output", None):
            usage = response.llm_output.get("token_usage", {}) or {}
            self.input_tokens += usage.get("prompt_tokens", 0) or 0
            self.output_tokens += usage.get("completion_tokens", 0) or 0

        self.calls += 1

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


# ─────────────────────────────────────────────────────────────────────────────
# Serialization — convert Argument / Attack dataclasses to plain dicts
# ─────────────────────────────────────────────────────────────────────────────

def serialize(obj: Any) -> Any:
    if is_dataclass(obj):
        return {k: serialize(v) for k, v in asdict(obj).items()}
    if isinstance(obj, list):
        return [serialize(x) for x in obj]
    if isinstance(obj, tuple):
        return [serialize(x) for x in obj]
    if isinstance(obj, dict):
        return {k: serialize(v) for k, v in obj.items()}
    return obj


# ─────────────────────────────────────────────────────────────────────────────
# Dataset / cache I/O
# ─────────────────────────────────────────────────────────────────────────────

def load_dataset() -> dict:
    with open(DATASET_PATH, encoding="utf-8") as f:
        return json.load(f)


def case_is_cached(case_id: str) -> bool:
    return (RESULTS_DIR / f"{case_id}.json").exists()


def save_result(case_def: dict, result: dict, tracker: TokenTracker) -> None:
    payload = {
        "case_id": case_def["case_id"],
        "case_definition": case_def,
        "result": serialize(result),
        "metadata": {
            "input_tokens": tracker.input_tokens,
            "output_tokens": tracker.output_tokens,
            "total_tokens": tracker.total_tokens,
            "llm_calls": tracker.calls,
        },
    }
    out_path = RESULTS_DIR / f"{case_def['case_id']}.json"
    out_path.write_text(
        json.dumps(payload, indent=2, default=str, ensure_ascii=False),
        encoding="utf-8",
    )


def log_failure(case_id: str, error: str) -> None:
    failed = {}
    if FAILED_LOG.exists():
        try:
            failed = json.loads(FAILED_LOG.read_text())
        except json.JSONDecodeError:
            failed = {}
    failed[case_id] = error
    FAILED_LOG.write_text(json.dumps(failed, indent=2), encoding="utf-8")


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline invocation with 429 backoff
# ─────────────────────────────────────────────────────────────────────────────

def run_one_case(case_def: dict) -> tuple:
    """Run one case end-to-end. Returns (result, TokenTracker).

    Retries on rate-limit errors with exponential backoff. Other exceptions
    propagate to the caller (treated as failures, logged but loop continues).
    """
    initial_state = make_initial_state(case_def["input_text"])
    tracker = TokenTracker()

    last_err = None
    for attempt in range(len(BACKOFF_SCHEDULE) + 1):
        try:
            result = app.invoke(initial_state, config={"callbacks": [tracker]})
            return result, tracker
        except Exception as e:
            err_text = str(e).lower()
            is_rate_limit = (
                "rate" in err_text
                or "429" in err_text
                or "too many requests" in err_text
                or "tokens per minute" in err_text
            )
            if not is_rate_limit:
                raise
            if attempt == len(BACKOFF_SCHEDULE):
                raise
            wait = BACKOFF_SCHEDULE[attempt]
            print(f"    ⚠ Rate limit. Backing off {wait}s "
                  f"(attempt {attempt + 1}/{len(BACKOFF_SCHEDULE)})...")
            time.sleep(wait)
            last_err = e

    raise last_err  # unreachable, but keeps the type checker quiet


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Test 1 + Test 5 pipeline over the labeled dataset."
    )
    parser.add_argument("--limit", type=int, default=None,
                        help="Run only the first N cases (sanity-check mode).")
    parser.add_argument("--sleep", type=int, default=DEFAULT_SLEEP_SECONDS,
                        help=f"Inter-case sleep seconds (default {DEFAULT_SLEEP_SECONDS}).")
    parser.add_argument("--force", action="store_true",
                        help="Re-run cases even if cached.")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    ds = load_dataset()
    cases = ds["cases"]
    if args.limit is not None:
        cases = cases[: args.limit]

    bar = "─" * 64
    print(bar)
    print(f" Test 1 + Test 5 runner")
    print(f" Dataset cases : {len(cases)}")
    print(f" Inter-case gap: {args.sleep}s")
    print(f" Results path  : {RESULTS_DIR.relative_to(PROJECT_ROOT)}")
    print(f" TPD ceiling   : {TPD_LIMIT:,} tokens (free tier)")
    print(f" Force re-run  : {args.force}")
    print(bar)

    session_tokens = 0
    ran = 0
    skipped = 0
    failed = 0
    correct = 0

    for i, case in enumerate(cases, start=1):
        cid = case["case_id"]
        label = case["expected_decision"]
        prefix = f"[{i:>2}/{len(cases)}] {cid:<10}"

        # 1. Cache check
        if not args.force and case_is_cached(cid):
            print(f"{prefix} ⤴ cached, skipping")
            skipped += 1
            continue

        # 2. TPD check (before sending more tokens)
        if session_tokens >= TPD_LIMIT:
            print()
            print(f"⛔ TPD limit reached: {session_tokens:,} / {TPD_LIMIT:,}")
            print(f"   Stopping. Already-completed cases are cached; resume tomorrow.")
            break
        if session_tokens >= TPD_WARN_THRESHOLD * TPD_LIMIT:
            pct = session_tokens / TPD_LIMIT * 100
            print(f"    ⚠ session at {session_tokens:,} ({pct:.0f}% of TPD)")

        # 3. Run the case
        try:
            result, tracker = run_one_case(case)
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            print(f"{prefix} ✗ FAILED — {err}")
            log_failure(cid, err)
            failed += 1
            # Still sleep before the next case to avoid back-to-back failures
            if i < len(cases):
                time.sleep(args.sleep)
            continue

        # 4. Verdict + save
        predicted = result.get("decision")
        ok = predicted == label
        if ok:
            correct += 1
        save_result(case, result, tracker)
        session_tokens += tracker.total_tokens
        ran += 1

        mark = "✓" if ok else "✗"
        print(f"{prefix} {mark} {predicted} (expected: {label}) | "
              f"{tracker.total_tokens:,} tokens ({tracker.calls} calls) | "
              f"session: {session_tokens:,} / {TPD_LIMIT:,}")

        # 5. Sleep before next case
        if i < len(cases):
            time.sleep(args.sleep)

    print(bar)
    print(f" Done. Ran: {ran} | Skipped (cached): {skipped} | Failed: {failed}")
    if ran > 0:
        print(f" Accuracy on freshly run cases: {correct}/{ran} = {correct / ran * 100:.1f}%")
    print(f" Session tokens used: {session_tokens:,} / {TPD_LIMIT:,}")
    print(bar)

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())