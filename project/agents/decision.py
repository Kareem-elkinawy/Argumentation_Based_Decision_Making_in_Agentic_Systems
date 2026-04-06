from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from state import ArgumentationState
from argumentation.argument import Argument
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model="llama-3.1-8b-instant", max_tokens=600)


# ─────────────────────────────────────────────
# VERDICT DERIVATION (deterministic — no LLM)
# ─────────────────────────────────────────────

def _derive_verdict(accepted_arguments: list[Argument]) -> tuple[str, list[str]]:
    """
    Derive verdict from accepted arguments.
    Priority:
    1. Any strict DENY accepted → DENY (unconditional)
    2. Only defeasible/exception DENY accepted → CONDITIONAL
    3. Only PERMIT accepted → PERMIT
    4. Nothing accepted → CONDITIONAL (unresolved conflict)
    """
    if not accepted_arguments:
        return "CONDITIONAL", ["No arguments were conclusively accepted — conflict unresolved"]

    strict_deny = [
        a for a in accepted_arguments
        if a.rule_type == "strict" and a.claim == "DENY"
    ]
    defeasible_deny = [
        a for a in accepted_arguments
        if a.rule_type == "defeasible" and a.claim == "DENY"
    ]
    exception_deny = [
        a for a in accepted_arguments
        if a.rule_type == "exception" and a.claim == "DENY"
    ]
    permit = [
        a for a in accepted_arguments
        if a.claim == "PERMIT"
    ]

    # Strict DENY always wins
    if strict_deny:
        return "DENY", []

    # Defeasible or exception DENY with no strict → CONDITIONAL
    if defeasible_deny or exception_deny:
        conditions = [a.description for a in defeasible_deny + exception_deny]
        return "CONDITIONAL", conditions

    # Only PERMIT accepted
    if permit:
        return "PERMIT", []

    return "CONDITIONAL", ["Undetermined compliance state"]


# ─────────────────────────────────────────────
# LLM JUSTIFICATION
# ─────────────────────────────────────────────

def _generate_justification(
    verdict: str,
    accepted: list[Argument],
    defeated: list[Argument],
    defeat_trace: list[dict],
    conditions: list[str]
) -> str:
    """Use LLM to justify the verdict based on the full deliberation."""
    accepted_text = "\n".join([
        f"- {a.id} ({a.rule_type}, {a.claim}): {a.description}"
        for a in accepted
    ]) or "None"

    defeated_text = "\n".join([
        f"- {a.id} ({a.rule_type}, {a.claim}): {a.description}"
        for a in defeated
    ]) or "None"

    trace_text = "\n".join([
        f"- [{e['step']}] {e['argument']} → {e['result']}: {e['reason']}"
        for e in defeat_trace
    ]) or "None"

    conditions_text = "\n".join(conditions) if conditions else "None"

    response = llm.invoke([
        SystemMessage(content="""You are an AI compliance officer delivering a final deployment decision.
Your justification must reference the argumentation that took place — 
which arguments were made, which were defeated, and why the verdict follows."""),
        HumanMessage(content=f"""Verdict: {verdict}

Accepted arguments:
{accepted_text}

Defeated arguments:
{defeated_text}

Defeat trace:
{trace_text}

Conditions (if CONDITIONAL):
{conditions_text}

Write a concise 3-sentence justification that:
1. States the verdict clearly
2. References the key accepted argument(s) that drove the decision
3. Explains what was defeated and why""")
    ])
    return response.content.strip()


# ─────────────────────────────────────────────
# AGENT FUNCTION
# ─────────────────────────────────────────────

def decision_agent(state: ArgumentationState) -> dict:
    """
    Decision Agent:
    - Derives verdict deterministically from accepted arguments
    - Generates LLM justification referencing full deliberation
    - Returns verdict, justification, conditions
    """
    accepted_arguments = state["accepted_arguments"]
    defeated_arguments = state["defeated_arguments"]
    defeat_trace = state["defeat_trace"]
    all_arguments = state["all_arguments"]

    # Handle no-conflict path (evaluator skipped)
    if not accepted_arguments and not defeated_arguments and all_arguments:
        accepted_arguments = all_arguments
        defeated_arguments = []

    # Derive verdict (deterministic)
    verdict, conditions = _derive_verdict(accepted_arguments)

    # Generate LLM justification
    justification = _generate_justification(
        verdict, accepted_arguments, defeated_arguments, defeat_trace, conditions
    )

    print(f"[Decision] Verdict    : {verdict}")
    if conditions:
        print(f"[Decision] Conditions : {conditions}")
    print(f"[Decision] Justification: {justification}")

    return {
        "verdict": verdict,
        "justification": justification,
        "conditions": conditions,
        "accepted_arguments": accepted_arguments,
        "defeated_arguments": defeated_arguments,
    }