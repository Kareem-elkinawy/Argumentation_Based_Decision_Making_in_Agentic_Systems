from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from state import ArgumentationState
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model="llama-3.1-8b-instant", max_tokens=500)


# ─────────────────────────────────────────────
# VERDICT DERIVATION (deterministic)
# ─────────────────────────────────────────────

def _derive_verdict(accepted_arguments: list) -> tuple[str, list[str]]:
    """
    Derive verdict from accepted arguments.
    Returns: (verdict, conditions)
    - verdict: "PERMIT" | "DENY" | "CONDITIONAL"
    - conditions: list of required fixes if CONDITIONAL
    """
    if not accepted_arguments:
        return "DENY", ["No arguments were accepted — system fails compliance check"]

    strict_deny = [a for a in accepted_arguments if a.rule_type == "strict" and a.claim == "DENY"]
    defeasible_deny = [a for a in accepted_arguments if a.rule_type == "defeasible" and a.claim == "DENY"]
    permit = [a for a in accepted_arguments if a.claim == "PERMIT"]

    # Strict DENY always wins
    if strict_deny:
        return "DENY", []

    # Defeasible DENY with no strict DENY → CONDITIONAL
    if defeasible_deny and not strict_deny:
        conditions = [arg.description for arg in defeasible_deny]
        return "CONDITIONAL", conditions

    # Only PERMIT arguments accepted
    if permit:
        return "PERMIT", []

    return "DENY", ["Undetermined compliance state"]


# ─────────────────────────────────────────────
# LLM JUSTIFICATION
# ─────────────────────────────────────────────

def _generate_final_justification(
    verdict: str,
    accepted_arguments: list,
    defeated_arguments: list,
    conditions: list[str]
) -> str:
    """Use LLM to generate a final human-readable justification for the verdict."""
    accepted_desc = [f"- {a.id} ({a.rule_type}, {a.claim}): {a.description}" for a in accepted_arguments]
    defeated_desc = [f"- {a.id} ({a.rule_type}, {a.claim}): {a.description}" for a in defeated_arguments]

    conditions_text = ""
    if conditions:
        conditions_text = f"\nRequired conditions to resolve: {', '.join(conditions)}"

    prompt = f"""You are an AI compliance officer delivering a final deployment decision.

Verdict: {verdict}

Accepted arguments:
{chr(10).join(accepted_desc) if accepted_desc else 'None'}

Defeated arguments:
{chr(10).join(defeated_desc) if defeated_desc else 'None'}
{conditions_text}

Write a concise 3-sentence final justification for this verdict that:
1. States the verdict clearly
2. References the key accepted argument(s) that drove the decision
3. Mentions what was overridden if anything was defeated"""

    response = llm.invoke([HumanMessage(content=prompt)])
    return response.content.strip()


# ─────────────────────────────────────────────
# AGENT FUNCTION
# ─────────────────────────────────────────────

def decision_agent(state: ArgumentationState) -> dict:
    """
    Decision agent: derives the final verdict from accepted arguments.
    - If evaluator was skipped (no conflicts), accepts all arguments directly
    - Derives verdict deterministically from accepted argument set
    - Generates LLM final justification
    - Returns verdict, justification, conditions to state
    """
    accepted_arguments = state["accepted_arguments"]
    defeated_arguments = state["defeated_arguments"]
    all_arguments = state["all_arguments"]

    # If evaluator was skipped (no conflicts) → all arguments are unattacked → accept all
    if not accepted_arguments and not defeated_arguments and all_arguments:
        accepted_arguments = all_arguments
        defeated_arguments = []

    # Derive verdict (deterministic)
    verdict, conditions = _derive_verdict(accepted_arguments)

    # Generate LLM justification
    justification = _generate_final_justification(
        verdict, accepted_arguments, defeated_arguments, conditions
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