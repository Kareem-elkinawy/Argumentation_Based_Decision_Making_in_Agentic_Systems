"""
Test 2 — Consistency runner.

Picks a subset of cases (default 10 — 5 clear + 5 borderline) and runs each one
N times (default 5) to measure how often verdicts agree across reruns.

Establishes the LLM noise floor — every subsequent noise test result is
interpreted against this baseline.

Results saved to evaluation/results/test2/<case_id>/run_<NN>.json so each
case's runs sit together. Cache resume works at the (case_id, run_id) level.

Usage:
    C:\Python313\python.exe evaluation/runner_consistency.py                 # 10 cases x 5 reruns
    C:\Python313\python.exe evaluation/runner_consistency.py --cases 6 --runs 3   # smaller pilot
    C:\Python313\python.exe evaluation/runner_consistency.py --sleep 120
    C:\Python313\python.exe evaluation/runner_consistency.py --force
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


RUNNER_DIR = Path(__file__).resolve().parent
RESULTS_ROOT = RUNNER_DIR / "results" / "test2"
DATASET_PATH = PROJECT_ROOT / "test_cases" / "dataset.json"

DEFAULT_SLEEP = 150
TPD_LIMIT = 500_000
BACKOFF_SCHEDULE = [30, 60, 120, 240]

DEFAULT_CASES = 10           # 5 clear + 5 borderline
DEFAULT_RUNS_PER_CASE = 5


# ─────────────────────────────────────────────────────────────────────────────
# Token tracker / serialization (same as runner.py)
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


# ─────────────────────────────────────────────────────────────────────────────
# Case subset selection — first N clear + first M borderline by case_id
# ─────────────────────────────────────────────────────────────────────────────

# Stratified subset locked for Test 2 — 5 clear + 5 borderline,
# one per domain across both difficulty levels, includes baseline-failure cases.
CONSISTENCY_SUBSET_IDS = [
    # Clear (5)
    "BIZ_001",   # business, failed in baseline
    "BIZ_003",   # business, easy case
    "TECH_002",  # tech
    "HIRE_003",  # hiring
    "OPS_002",   # operations
    # Borderline (5)
    "BIZ_005",   # business, failed in baseline
    "TECH_005",  # tech, failed in baseline
    "HIRE_005",  # hiring, failed in baseline
    "OPS_005",   # operations, passed in baseline
    "HIRE_009",  # extra borderline for sample size
]


def pick_subset(all_cases: list, total: int = None) -> list:
    """Return the locked stratified subset for Test 2.
    `total` is ignored — we use the fixed CONSISTENCY_SUBSET_IDS list."""
    by_id = {c["case_id"]: c for c in all_cases}
    missing = [cid for cid in CONSISTENCY_SUBSET_IDS if cid not in by_id]
    if missing:
        raise ValueError(f"Consistency subset references unknown case_ids: {missing}")
    return [by_id[cid] for cid in CONSISTENCY_SUBSET_IDS]

def case_run_cached(case_id: str, run_id: int) -> bool:
    return (RESULTS_ROOT / case_id / f"run_{run_id:02d}.json").exists()


def save_run(case_def: dict, run_id: int, result: dict, tracker: TokenTracker) -> None:
    out_dir = RESULTS_ROOT / case_def["case_id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "case_id": case_def["case_id"],
        "run_id": run_id,
        "case_definition": case_def,
        "result": serialize(result),
        "metadata": {
            "input_tokens": tracker.input_tokens,
            "output_tokens": tracker.output_tokens,
            "total_tokens": tracker.total_tokens,
            "llm_calls": tracker.calls,
        },
    }
    (out_dir / f"run_{run_id:02d}.json").write_text(
        json.dumps(payload, indent=2, default=str, ensure_ascii=False)
    )


def log_failure(case_id: str, run_id: int, error: str) -> None:
    log_path = RESULTS_ROOT / "_failed.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    data = {}
    if log_path.exists():
        try:
            data = json.loads(log_path.read_text())
        except json.JSONDecodeError:
            data = {}
    data[f"{case_id}::run_{run_id:02d}"] = error
    log_path.write_text(json.dumps(data, indent=2))


def run_one(case_def: dict) -> tuple:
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Test 2 - consistency runner.")
    parser.add_argument("--cases", type=int, default=DEFAULT_CASES,
                        help=f"How many cases to use (default {DEFAULT_CASES}).")
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS_PER_CASE,
                        help=f"How many reruns per case (default {DEFAULT_RUNS_PER_CASE}).")
    parser.add_argument("--sleep", type=int, default=DEFAULT_SLEEP,
                        help=f"Inter-run sleep seconds (default {DEFAULT_SLEEP}).")
    parser.add_argument("--force", action="store_true",
                        help="Re-run cases even if cached.")
    args = parser.parse_args()

    with open(DATASET_PATH, encoding="utf-8") as f:
        ds = json.load(f)
    subset = pick_subset(ds["cases"], args.cases)

    bar = "-" * 64
    print(bar)
    print(f" Test 2 - Consistency runner")
    print(f" Cases (subset)    : {len(subset)}")
    print(f" Runs per case     : {args.runs}")
    print(f" Total runs        : {len(subset) * args.runs}")
    print(f" Inter-run sleep   : {args.sleep}s")
    print(f" TPD ceiling       : {TPD_LIMIT:,}")
    print(bar)
    for c in subset:
        print(f"   {c['case_id']:<10}  {c['difficulty']:<10}  {c['domain']}")

    session_tokens = 0
    total_runs = ran = skipped = failed = 0

    for case in subset:
        cid = case["case_id"]
        for run_id in range(1, args.runs + 1):
            total_runs += 1
            prefix = f"[{total_runs:>3}/{len(subset) * args.runs}] {cid}/run_{run_id:02d}"

            if not args.force and case_run_cached(cid, run_id):
                print(f"{prefix}  cached, skipping")
                skipped += 1
                continue

            if session_tokens >= TPD_LIMIT:
                print(f"\n[stopping] TPD limit reached: {session_tokens:,} / {TPD_LIMIT:,}. Resume tomorrow.")
                return 0

            try:
                result, tracker = run_one(case)
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
                print(f"{prefix}  FAILED -- {err}")
                log_failure(cid, run_id, err)
                failed += 1
                time.sleep(args.sleep)
                continue

            save_run(case, run_id, result, tracker)
            session_tokens += tracker.total_tokens
            ran += 1
            print(f"{prefix}  {result.get('decision')} | "
                  f"{tracker.total_tokens:,} tokens | session: {session_tokens:,}")
            time.sleep(args.sleep)

    print(bar)
    print(f" Done. Ran: {ran} | Skipped (cached): {skipped} | Failed: {failed}")
    print(f" Session tokens: {session_tokens:,} / {TPD_LIMIT:,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())