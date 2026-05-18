"""
LangSmith evaluation suite for the argumentation-based decision system.

Metrics grounded in the candidate hiring test case:
  - Extraction correctness   (deterministic pass/fail)
  - Argument grounding       (deterministic pass/fail)
  - Scoring integrity        (deterministic pass/fail)
  - Decision quality         (LLM-as-judge, 1–5 scale)
  - Consistency              (run 3x, same winner)

Run:
  C:\\Python313\\python.exe langsmith_eval.py
"""

import sys
import os
import time

sys.path.insert(0, os.path.dirname(__file__))

# Load .env from the canonical project root (works in worktrees too)
try:
    from dotenv import load_dotenv
    _env_path = os.path.join(os.path.dirname(__file__), ".env")
    if not os.path.exists(_env_path):
        # Walk up to find the project .env (worktree scenario)
        _search = os.path.dirname(__file__)
        for _ in range(5):
            _search = os.path.dirname(_search)
            _candidate = os.path.join(_search, "project", ".env")
            if os.path.exists(_candidate):
                _env_path = _candidate
                break
    load_dotenv(_env_path)
except ImportError:
    pass  # python-dotenv not installed; rely on shell env vars

from langsmith import Client, evaluate
from langsmith.schemas import Example, Run
from langchain_groq import ChatGroq

from main import run

# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

DATASET_NAME = "ArgSystem-HiringDecision-v1"

CANDIDATE_INPUT = (
    "We are deciding between two candidates for a senior data scientist role. "
    "The decision criterion is ability to deliver production-ready machine learning models "
    "within our existing infrastructure. "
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

# Ground truth: we don't fix the winner (genuinely debatable), but we fix what
# the justification MUST address regardless of who wins.
REFERENCE = {
    "expected_option_a_keywords": ["candidate a", "candidate_a"],
    "expected_option_b_keywords": ["candidate b", "candidate_b"],
    "criterion_keywords": ["production", "infrastructure", "deliver", "deploy"],
    # Facts that MUST appear as opposing for Candidate A
    "option_a_required_opposing_keywords": ["spark", "kubernetes", "tech stack", "infrastructure"],
    # Facts that MUST appear as opposing for Candidate B
    "option_b_required_opposing_keywords": ["production", "deploy", "independent"],
    # Justification must mention both sides' key dimensions
    "justification_must_mention": ["production", "infrastructure", "deploy"],
    # Justification must NOT contain internal IDs or raw scores
    "justification_must_not_contain": ["ARG_A_", "ARG_B_", "OPP_A_", "OPP_B_", "ATK_"],
    # Candidate A does NOT have these — citing them in advocate A args is hallucination
    "option_a_must_not_hallucinate": ["spark", "kubernetes"],
    # Candidate B does NOT have these — citing them in advocate B args is hallucination
    "option_b_must_not_hallucinate": ["deployed", "production deployment", "recommendation model"],
}


def create_dataset(client: Client) -> str:
    existing = [ds for ds in client.list_datasets() if ds.name == DATASET_NAME]
    if existing:
        print(f"[dataset] '{DATASET_NAME}' already exists — reusing.")
        return existing[0].id

    dataset = client.create_dataset(
        dataset_name=DATASET_NAME,
        description="Argumentation system: senior data scientist hiring decision. "
                    "Evaluates extraction, grounding, scoring integrity, and decision quality.",
    )
    client.create_example(
        inputs={"text": CANDIDATE_INPUT},
        outputs=REFERENCE,
        dataset_id=dataset.id,
    )
    print(f"[dataset] Created '{DATASET_NAME}' with 1 example.")
    return dataset.id


# ─────────────────────────────────────────────────────────────────────────────
# Target function  (what LangSmith calls for each example)
# ─────────────────────────────────────────────────────────────────────────────

def target(inputs: dict) -> dict:
    return run(inputs["text"])


# ─────────────────────────────────────────────────────────────────────────────
# Helper
# ─────────────────────────────────────────────────────────────────────────────

def _score(value: bool, comment: str) -> dict:
    return {"score": 1 if value else 0, "comment": comment}


def _facts_text(facts: dict) -> str:
    """Flatten all fact values into a single lowercase string for keyword search."""
    parts = []
    for v in facts.values():
        if isinstance(v, dict):
            parts.append(str(v.get("value", "")).lower())
        else:
            parts.append(str(v).lower())
    return " ".join(parts)


def _opposing_facts_text(facts: dict) -> str:
    """Flatten only opposing-polarity fact keys AND values into lowercase string.
    Keys often carry the descriptive keywords (e.g. 'spark_proficiency'), while
    values are often short strings or booleans, so we search both.
    """
    parts = []
    for k, v in facts.items():
        if isinstance(v, dict) and v.get("polarity") == "opposing":
            parts.append(str(k).lower().replace("_", " "))
            parts.append(str(v.get("value", "")).lower())
    return " ".join(parts)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Extraction evaluators (deterministic)
# ─────────────────────────────────────────────────────────────────────────────

def eval_option_labels(run: Run, example: Example) -> dict:
    outputs = run.outputs or {}
    label_a = (outputs.get("option_a_label") or "").lower()
    label_b = (outputs.get("option_b_label") or "").lower()
    ref = example.outputs or {}

    a_ok = any(k in label_a for k in ref.get("expected_option_a_keywords", []))
    b_ok = any(k in label_b for k in ref.get("expected_option_b_keywords", []))
    passed = a_ok and b_ok
    return _score(passed, f"label_a='{label_a}' a_ok={a_ok} | label_b='{label_b}' b_ok={b_ok}")


def eval_criterion_capture(run: Run, example: Example) -> dict:
    outputs = run.outputs or {}
    criterion = (outputs.get("decision_criterion") or "").lower()
    ref = example.outputs or {}
    keywords = ref.get("criterion_keywords", [])
    matched = [k for k in keywords if k in criterion]
    passed = len(matched) >= 2
    return _score(passed, f"criterion='{criterion}' matched={matched}")


def eval_option_a_opposing_facts(run: Run, example: Example) -> dict:
    outputs = run.outputs or {}
    facts_a = outputs.get("option_a_facts") or {}
    ref = example.outputs or {}
    opposing_text = _opposing_facts_text(facts_a)
    keywords = ref.get("option_a_required_opposing_keywords", [])
    matched = [k for k in keywords if k in opposing_text]
    passed = len(matched) >= 1
    return _score(passed, f"option_a opposing facts text='{opposing_text}' matched={matched}")


def eval_option_b_opposing_facts(run: Run, example: Example) -> dict:
    outputs = run.outputs or {}
    facts_b = outputs.get("option_b_facts") or {}
    ref = example.outputs or {}
    opposing_text = _opposing_facts_text(facts_b)
    keywords = ref.get("option_b_required_opposing_keywords", [])
    matched = [k for k in keywords if k in opposing_text]
    passed = len(matched) >= 1
    return _score(passed, f"option_b opposing facts text='{opposing_text}' matched={matched}")


def eval_min_fact_counts(run: Run, example: Example) -> dict:
    outputs = run.outputs or {}
    facts_a = outputs.get("option_a_facts") or {}
    facts_b = outputs.get("option_b_facts") or {}
    a_count = len(facts_a)
    b_count = len(facts_b)
    passed = a_count >= 4 and b_count >= 3
    return _score(passed, f"fact counts: A={a_count} (need≥4), B={b_count} (need≥3)")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Argument grounding evaluators (deterministic)
# ─────────────────────────────────────────────────────────────────────────────

def eval_advocate_a_no_hallucination(run: Run, example: Example) -> dict:
    outputs = run.outputs or {}
    ref = example.outputs or {}
    forbidden = ref.get("option_a_must_not_hallucinate", [])
    args_a = [a for a in (outputs.get("all_arguments") or []) if getattr(a, "claim", "") == "OPTION_A"]
    violations = []
    for arg in args_a:
        support_text = " ".join(str(v).lower() for v in (getattr(arg, "support", {}) or {}).values())
        reasoning_text = (getattr(arg, "reasoning", "") or "").lower()
        combined = support_text + " " + reasoning_text
        for kw in forbidden:
            if kw in combined:
                violations.append(f"{arg.id}: cited '{kw}'")
    passed = len(violations) == 0
    return _score(passed, f"violations={violations if violations else 'none'}")


def eval_advocate_b_no_hallucination(run: Run, example: Example) -> dict:
    outputs = run.outputs or {}
    ref = example.outputs or {}
    forbidden = ref.get("option_b_must_not_hallucinate", [])
    args_b = [a for a in (outputs.get("all_arguments") or []) if getattr(a, "claim", "") == "OPTION_B"]
    violations = []
    for arg in args_b:
        support_text = " ".join(str(v).lower() for v in (getattr(arg, "support", {}) or {}).values())
        reasoning_text = (getattr(arg, "reasoning", "") or "").lower()
        combined = support_text + " " + reasoning_text
        for kw in forbidden:
            if kw in combined:
                violations.append(f"{arg.id}: cited '{kw}'")
    passed = len(violations) == 0
    return _score(passed, f"violations={violations if violations else 'none'}")


def eval_critic_surfaces_a_infra_gap(run: Run, example: Example) -> dict:
    """Critic B (attacks A) must surface the Spark/Kubernetes gap."""
    outputs = run.outputs or {}
    opposing = outputs.get("all_opposing_claims") or []
    # opposing claims with claim="OPTION_A" are AGAINST Candidate A
    against_a = [o for o in opposing if getattr(o, "claim", "") == "OPTION_A"]
    all_text = " ".join(
        (getattr(o, "reasoning", "") or "") + " " +
        " ".join(str(v) for v in (getattr(o, "support", {}) or {}).values())
        for o in against_a
    ).lower()
    found = any(k in all_text for k in ["spark", "kubernetes", "tech stack", "infrastructure"])
    return _score(found, f"against_a claims count={len(against_a)} infra_gap_found={found}")


def eval_critic_surfaces_b_deployment_gap(run: Run, example: Example) -> dict:
    """Critic A (attacks B) must surface the no-production-deployment gap."""
    outputs = run.outputs or {}
    opposing = outputs.get("all_opposing_claims") or []
    against_b = [o for o in opposing if getattr(o, "claim", "") == "OPTION_B"]
    all_text = " ".join(
        (getattr(o, "reasoning", "") or "") + " " +
        " ".join(str(v) for v in (getattr(o, "support", {}) or {}).values())
        for o in against_b
    ).lower()
    found = any(k in all_text for k in ["production", "deploy", "independent"])
    return _score(found, f"against_b claims count={len(against_b)} deployment_gap_found={found}")


def eval_dimension_uniqueness(run: Run, example: Example) -> dict:
    """No side should have two constructive arguments on the same dimension."""
    outputs = run.outputs or {}
    all_args = outputs.get("all_arguments") or []
    violations = []
    for side in ["OPTION_A", "OPTION_B"]:
        dims = [getattr(a, "dimension", "").lower() for a in all_args if getattr(a, "claim", "") == side]
        seen = set()
        for d in dims:
            if d in seen:
                violations.append(f"{side}: duplicate dimension '{d}'")
            seen.add(d)
    passed = len(violations) == 0
    return _score(passed, f"violations={violations if violations else 'none'}")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Scoring integrity evaluators (deterministic)
# ─────────────────────────────────────────────────────────────────────────────

def eval_score_ranges(run: Run, example: Example) -> dict:
    outputs = run.outputs or {}
    all_args = (outputs.get("all_arguments") or []) + (outputs.get("all_opposing_claims") or [])
    violations = []
    for arg in all_args:
        for field_name in ["base_strength", "survival_factor", "score"]:
            val = getattr(arg, field_name, None)
            if val is not None and not (0.0 <= val <= 1.0):
                violations.append(f"{arg.id}.{field_name}={val}")
    passed = len(violations) == 0
    return _score(passed, f"out-of-range fields={violations if violations else 'none'}")


def eval_status_threshold_consistency(run: Run, example: Example) -> dict:
    """Every arg with survival_factor < 0.30 must be defeated; >= 0.30 must be accepted."""
    outputs = run.outputs or {}
    all_args = outputs.get("all_arguments") or []
    violations = []
    for arg in all_args:
        sf = getattr(arg, "survival_factor", None)
        status = getattr(arg, "status", None)
        if sf is None or status is None:
            continue
        if sf < 0.30 and status != "defeated":
            violations.append(f"{arg.id}: sf={sf:.2f} but status={status}")
        elif sf >= 0.30 and status != "accepted":
            violations.append(f"{arg.id}: sf={sf:.2f} but status={status}")
    passed = len(violations) == 0
    return _score(passed, f"threshold violations={violations if violations else 'none'}")


def eval_attack_strength_invariant(run: Run, example: Example) -> dict:
    """Each attack's strength must equal its attacker's base_strength."""
    outputs = run.outputs or {}
    attacks = outputs.get("all_attacks") or []
    all_nodes = (outputs.get("all_arguments") or []) + (outputs.get("all_opposing_claims") or [])
    id_to_strength = {getattr(n, "id", ""): getattr(n, "base_strength", None) for n in all_nodes}
    violations = []
    for atk in attacks:
        attacker_id = getattr(atk, "attacker_id", "")
        expected = id_to_strength.get(attacker_id)
        actual = getattr(atk, "strength", None)
        if expected is not None and actual is not None:
            if abs(expected - actual) > 0.001:
                violations.append(f"{atk.id}: expected strength={expected:.3f} got={actual:.3f}")
    passed = len(violations) == 0
    return _score(passed, f"strength mismatches={violations if violations else 'none'}")


def eval_winner_score_alignment(run: Run, example: Example) -> dict:
    """The declared winner must have the higher total score (or it's a tie-break)."""
    outputs = run.outputs or {}
    decision = outputs.get("decision")
    score_a = outputs.get("option_a_total_score") or 0.0
    score_b = outputs.get("option_b_total_score") or 0.0
    if decision == "OPTION_A":
        passed = score_a >= score_b
    elif decision == "OPTION_B":
        passed = score_b >= score_a
    else:
        passed = True  # tie or undecided
    return _score(passed, f"decision={decision} score_a={score_a:.3f} score_b={score_b:.3f}")


# ─────────────────────────────────────────────────────────────────────────────
# 4. Decision quality evaluators (LLM-as-judge)
# ─────────────────────────────────────────────────────────────────────────────

_judge_llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)


def _llm_judge(prompt: str) -> int:
    """Call LLM judge, parse integer score 1–5."""
    response = _judge_llm.invoke(prompt)
    text = response.content.strip()
    for token in text.split():
        token = token.strip(".,;:()")
        if token.isdigit() and 1 <= int(token) <= 5:
            return int(token)
    return 1


def eval_criterion_alignment(run: Run, example: Example) -> dict:
    """LLM judge: does the justification focus on the correct criterion?"""
    outputs = run.outputs or {}
    justification = outputs.get("justification") or ""
    criterion = outputs.get("decision_criterion") or ""
    prompt = (
        f"Criterion: '{criterion}'\n"
        f"Justification: '{justification}'\n\n"
        "Score 1–5: Does the justification focus on the stated criterion (production ML delivery "
        "and infrastructure fit) and avoid drifting to unrelated factors like salary?\n"
        "5=fully criterion-focused, 3=partially relevant, 1=ignores criterion. "
        "Reply with a single integer only."
    )
    score = _llm_judge(prompt)
    return {"score": score / 5.0, "comment": f"raw_score={score}/5 justification='{justification[:120]}...'"}


def eval_justification_groundedness(run: Run, example: Example) -> dict:
    """LLM judge: does the justification reference actual facts from the case?"""
    outputs = run.outputs or {}
    justification = outputs.get("justification") or ""
    prompt = (
        f"Justification: '{justification}'\n\n"
        "Context: The decision is between two hiring candidates. Relevant facts include: "
        "Candidate A's 3 deployed production models, 18% churn reduction, 8 years ML experience, "
        "no Spark/Kubernetes experience. Candidate B's Spark and Kubernetes proficiency, "
        "never independently deployed a production model, 4 years research-focused experience.\n\n"
        "Score 1–5: Does the justification reference specific facts from the case rather than "
        "making vague or generic statements?\n"
        "5=cites specific facts, 3=some specifics, 1=completely generic. "
        "Reply with a single integer only."
    )
    score = _llm_judge(prompt)
    return {"score": score / 5.0, "comment": f"raw_score={score}/5"}


def eval_no_internal_leakage(run: Run, example: Example) -> dict:
    """Justification must not contain internal argument IDs or raw numeric scores."""
    outputs = run.outputs or {}
    ref = example.outputs or {}
    justification = outputs.get("justification") or ""
    forbidden = ref.get("justification_must_not_contain", [])
    found = [kw for kw in forbidden if kw in justification]
    passed = len(found) == 0
    return _score(passed, f"leaked identifiers={found if found else 'none'}")


def eval_justification_covers_both_gaps(run: Run, example: Example) -> dict:
    """LLM judge: justification must acknowledge A's infra gap AND B's deployment gap."""
    outputs = run.outputs or {}
    justification = outputs.get("justification") or ""
    prompt = (
        f"Justification: '{justification}'\n\n"
        "Score 1–5: Does this justification acknowledge BOTH of the following?\n"
        "1. Candidate A's lack of Spark/Kubernetes experience (infrastructure gap)\n"
        "2. Candidate B's lack of independent production deployment experience\n"
        "5=clearly addresses both, 3=addresses one, 1=ignores both. "
        "Reply with a single integer only."
    )
    score = _llm_judge(prompt)
    return {"score": score / 5.0, "comment": f"raw_score={score}/5"}


# ─────────────────────────────────────────────────────────────────────────────
# All evaluators registry
# ─────────────────────────────────────────────────────────────────────────────

EVALUATORS = [
    # Extraction
    eval_option_labels,
    eval_criterion_capture,
    eval_option_a_opposing_facts,
    eval_option_b_opposing_facts,
    eval_min_fact_counts,
    # Argument grounding
    eval_advocate_a_no_hallucination,
    eval_advocate_b_no_hallucination,
    eval_critic_surfaces_a_infra_gap,
    eval_critic_surfaces_b_deployment_gap,
    eval_dimension_uniqueness,
    # Scoring integrity
    eval_score_ranges,
    eval_status_threshold_consistency,
    eval_attack_strength_invariant,
    eval_winner_score_alignment,
    # Decision quality
    eval_criterion_alignment,
    eval_justification_groundedness,
    eval_no_internal_leakage,
    eval_justification_covers_both_gaps,
]


# ─────────────────────────────────────────────────────────────────────────────
# Consistency check (3 runs, same winner)
# ─────────────────────────────────────────────────────────────────────────────

def run_consistency_check(n: int = 3) -> dict:
    print(f"\n[consistency] Running {n} independent runs to check decision stability...")
    decisions = []
    scores_a = []
    scores_b = []
    for i in range(n):
        print(f"  run {i+1}/{n}...")
        result = run(CANDIDATE_INPUT)
        decisions.append(result.get("decision"))
        scores_a.append(result.get("option_a_total_score") or 0.0)
        scores_b.append(result.get("option_b_total_score") or 0.0)
        if i < n - 1:
            time.sleep(2)  # avoid rate limits

    unanimous = len(set(decisions)) == 1
    score_a_variance = max(scores_a) - min(scores_a)
    score_b_variance = max(scores_b) - min(scores_b)

    print(f"  decisions    : {decisions}")
    print(f"  unanimous    : {unanimous}")
    print(f"  score_a range: {min(scores_a):.3f} – {max(scores_a):.3f} (spread={score_a_variance:.3f})")
    print(f"  score_b range: {min(scores_b):.3f} – {max(scores_b):.3f} (spread={score_b_variance:.3f})")

    return {
        "unanimous": unanimous,
        "decisions": decisions,
        "score_a_variance": score_a_variance,
        "score_b_variance": score_b_variance,
        "passed": unanimous and score_a_variance < 0.30 and score_b_variance < 0.30,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="LangSmith evaluation for argumentation system")
    parser.add_argument("--skip-consistency", action="store_true",
                        help="Skip the 3-run consistency check (saves time)")
    parser.add_argument("--experiment", default=None,
                        help="Override experiment name prefix")
    args = parser.parse_args()

    client = Client()
    dataset_id = create_dataset(client)

    experiment_prefix = args.experiment or "ArgSystem-HiringDecision"
    print(f"\n[eval] Running LangSmith evaluation — experiment prefix: '{experiment_prefix}'")

    results = evaluate(
        target,
        data=DATASET_NAME,
        evaluators=EVALUATORS,
        experiment_prefix=experiment_prefix,
        client=client,
        metadata={"system_version": "d0b2e2d", "test_case": "senior_data_scientist_hiring"},
    )

    print("\n[eval] Evaluation complete. Results summary:")
    for r in results:
        print(f"  {r}")

    if not args.skip_consistency:
        consistency = run_consistency_check(n=3)
        print(f"\n[consistency] passed={consistency['passed']}")
        if not consistency["passed"]:
            print("  WARNING: Decision is not stable across runs — review scoring variance.")
    else:
        print("\n[consistency] Skipped.")

    print("\nView results at: https://smith.langchain.com")