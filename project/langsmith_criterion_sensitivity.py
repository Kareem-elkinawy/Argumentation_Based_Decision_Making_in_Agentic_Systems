"""
LangSmith Criterion Sensitivity Test for the argumentation-based decision system.

Goal: Prove that the decision criterion drives the outcome.

Setup: Same candidate facts (A and B). Three different criteria. The system should
pick a different winner for each criterion.

Pass condition: At least 2/3 cases match the expected winner.

Run:
  C:\\Python313\\python.exe langsmith_criterion_sensitivity.py
"""

import sys
import os
import time

sys.path.insert(0, os.path.dirname(__file__))

# Load .env (same pattern as the main eval)
try:
    from dotenv import load_dotenv
    _env_path = os.path.join(os.path.dirname(__file__), ".env")
    if not os.path.exists(_env_path):
        _search = os.path.dirname(__file__)
        for _ in range(5):
            _search = os.path.dirname(_search)
            _candidate = os.path.join(_search, "project", ".env")
            if os.path.exists(_candidate):
                _env_path = _candidate
                break
    load_dotenv(_env_path)
except ImportError:
    pass

from langsmith import Client, evaluate
from langsmith.schemas import Example, Run
from langchain_groq import ChatGroq

from main import run

# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

DATASET_NAME = "ArgSystem-CriterionSensitivity-v1"

# Shared candidate facts. Only the criterion sentence changes per test case.
CANDIDATE_FACTS = (
    "We are deciding between two candidates for a senior data scientist role. "
    "{criterion_sentence} "
    "Candidate A has 8 years of experience in machine learning, with 5 years specifically "
    "in production ML systems. She has deployed 3 real-time recommendation models at her "
    "previous company, reducing customer churn by 18 percent. She has no prior experience "
    "with our tech stack, which uses Spark and Kubernetes. Her salary expectation is "
    "95,000 dollars annually. "
    "Candidate B has 4 years of experience in data science, primarily in research and "
    "prototyping roles. He has strong theoretical knowledge and published 2 papers on model "
    "optimization. He is proficient in Spark and has worked with Kubernetes in a previous "
    "project. His salary expectation is 78,000 dollars annually. He has not deployed a "
    "model to production independently before."
)

TEST_CASES = [
    {
        "name": "onboarding_speed",
        "criterion_sentence": (
            "The decision criterion is to minimize onboarding time and infrastructure "
            "ramp-up so the new hire can be productive on our Spark and Kubernetes stack "
            "as quickly as possible."
        ),
        "expected_winner": "OPTION_B",
        "criterion_focus_keywords": ["onboarding", "ramp", "spark", "kubernetes", "infrastructure", "stack", "quickly", "immediately"],
    },
    {
        "name": "proven_production_impact",
        "criterion_sentence": (
            "The decision criterion is to maximize proven track record of delivering "
            "production-grade machine learning models with measurable business impact."
        ),
        "expected_winner": "OPTION_A",
        "criterion_focus_keywords": ["track record", "deployed", "production", "impact", "churn", "models", "experience"],
    },
    {
        "name": "budget_efficiency",
        "criterion_sentence": (
            "The decision criterion is budget efficiency: getting adequate technical "
            "capability at the lowest salary cost."
        ),
        "expected_winner": "OPTION_B",
        "criterion_focus_keywords": ["salary", "cost", "budget", "cheaper", "efficient", "affordable", "lower"],
    },
]


def create_dataset(client: Client) -> str:
    existing = [ds for ds in client.list_datasets() if ds.name == DATASET_NAME]
    if existing:
        print(f"[dataset] '{DATASET_NAME}' already exists — reusing.")
        return existing[0].id

    dataset = client.create_dataset(
        dataset_name=DATASET_NAME,
        description="Criterion sensitivity: same candidate facts, 3 different criteria. "
                    "Tests whether the decision criterion drives the outcome.",
    )

    for case in TEST_CASES:
        text = CANDIDATE_FACTS.format(criterion_sentence=case["criterion_sentence"])
        client.create_example(
            inputs={"text": text, "case_name": case["name"]},
            outputs={
                "expected_winner": case["expected_winner"],
                "criterion_focus_keywords": case["criterion_focus_keywords"],
            },
            dataset_id=dataset.id,
        )

    print(f"[dataset] Created '{DATASET_NAME}' with {len(TEST_CASES)} examples.")
    return dataset.id


# ─────────────────────────────────────────────────────────────────────────────
# Target
# ─────────────────────────────────────────────────────────────────────────────

# Throttle: enforce a minimum gap between target invocations to stay under Groq's
# 6000 tokens-per-minute limit (each full pipeline run consumes ~5500 tokens).
_MIN_GAP_SECONDS = 120
_last_call_time = [0.0]


def target(inputs: dict) -> dict:
    elapsed = time.time() - _last_call_time[0]
    if _last_call_time[0] > 0 and elapsed < _MIN_GAP_SECONDS:
        wait = _MIN_GAP_SECONDS - elapsed
        print(f"\n[throttle] Waiting {wait:.0f}s before next case to avoid rate limit...")
        time.sleep(wait)
    _last_call_time[0] = time.time()
    return run(inputs["text"])


# ─────────────────────────────────────────────────────────────────────────────
# Evaluators
# ─────────────────────────────────────────────────────────────────────────────

def eval_correct_winner(run: Run, example: Example) -> dict:
    """Deterministic: does the decision match the expected winner for this criterion?"""
    outputs = run.outputs or {}
    ref = example.outputs or {}
    actual = outputs.get("decision")
    expected = ref.get("expected_winner")
    passed = actual == expected
    score_a = outputs.get("option_a_total_score") or 0.0
    score_b = outputs.get("option_b_total_score") or 0.0
    return {
        "score": 1 if passed else 0,
        "comment": f"expected={expected} actual={actual} (score_a={score_a:.3f}, score_b={score_b:.3f})",
    }


_judge_llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)


def _llm_judge_int(prompt: str) -> int:
    response = _judge_llm.invoke(prompt)
    text = response.content.strip()
    for token in text.split():
        token = token.strip(".,;:()")
        if token.isdigit() and 1 <= int(token) <= 5:
            return int(token)
    return 1


def eval_justification_reflects_criterion(run: Run, example: Example) -> dict:
    """LLM-as-judge: does the justification reflect what this specific criterion emphasizes?"""
    outputs = run.outputs or {}
    ref = example.outputs or {}
    justification = outputs.get("justification") or ""
    criterion = outputs.get("decision_criterion") or ""
    focus_keywords = ref.get("criterion_focus_keywords", [])

    # Fast keyword overlap check (cheap signal)
    just_lower = justification.lower()
    matched_keywords = [k for k in focus_keywords if k in just_lower]

    prompt = (
        f"Decision criterion: '{criterion}'\n"
        f"Justification: '{justification}'\n\n"
        f"Score 1–5: Does the justification visibly use this specific criterion to reason "
        f"about the decision? It should reference themes related to the criterion "
        f"(not just generic statements about both candidates).\n"
        f"5=clearly criterion-driven reasoning, 3=somewhat reflects the criterion, "
        f"1=generic with no criterion-specific reasoning. Reply with a single integer only."
    )
    score = _llm_judge_int(prompt)
    return {
        "score": score / 5.0,
        "comment": f"raw={score}/5 | keyword_matches={matched_keywords}",
    }


EVALUATORS = [
    eval_correct_winner,
    eval_justification_reflects_criterion,
]


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    client = Client()
    create_dataset(client)

    print(f"\n[eval] Running criterion sensitivity evaluation...")

    results = evaluate(
        target,
        data=DATASET_NAME,
        evaluators=EVALUATORS,
        experiment_prefix="ArgSystem-CriterionSensitivity",
        client=client,
        metadata={"test_type": "criterion_sensitivity"},
        max_concurrency=1,
    )

    # ── Compute pass/fail summary ────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("CRITERION SENSITIVITY SUMMARY")
    print("=" * 70)

    correct_count = 0
    total = 0
    for r in results:
        total += 1
        example = r.get("example") if isinstance(r, dict) else getattr(r, "example", None)
        run_obj = r.get("run") if isinstance(r, dict) else getattr(r, "run", None)
        eval_results = r.get("evaluation_results") if isinstance(r, dict) else getattr(r, "evaluation_results", None)

        case_name = "?"
        if example is not None:
            inputs = example.inputs if hasattr(example, "inputs") else example.get("inputs", {})
            case_name = inputs.get("case_name", "?")

        winner_score = None
        if eval_results:
            results_list = eval_results.get("results") if isinstance(eval_results, dict) else eval_results
            for er in (results_list or []):
                key = er.key if hasattr(er, "key") else er.get("key")
                if key == "eval_correct_winner":
                    winner_score = er.score if hasattr(er, "score") else er.get("score")
                    break

        passed = winner_score == 1
        if passed:
            correct_count += 1
        print(f"  [{'PASS' if passed else 'FAIL'}] {case_name}")

    print("-" * 70)
    suite_passed = correct_count >= 2
    print(f"Correct winners: {correct_count}/{total}")
    print(f"Suite verdict  : {'PASS' if suite_passed else 'FAIL'} (threshold: ≥ 2/3)")
    print("=" * 70)
    print("\nView results at: https://smith.langchain.com")