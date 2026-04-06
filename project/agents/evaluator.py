from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from state import ArgumentationState
from argumentation.attack_graph import build_attack_graph
from argumentation.semantics import compute_accepted_arguments
from argumentation.argument import Argument
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model="llama-3.1-8b-instant", max_tokens=500)


# ─────────────────────────────────────────────
# LLM EXPLANATION
# ─────────────────────────────────────────────

def _generate_evaluation_explanation(
    accepted: list[Argument],
    defeated: list[Argument],
    trace: list[dict]
) -> str:
    """Use LLM to explain the evaluation outcome."""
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
        for e in trace
    ]) or "None"

    response = llm.invoke([
        SystemMessage(content="You are an AI compliance evaluator explaining an argument evaluation outcome."),
        HumanMessage(content=f"""Accepted arguments:
{accepted_text}

Defeated arguments:
{defeated_text}

Defeat trace:
{trace_text}

Write a concise 2-3 sentence explanation of why these arguments were 
accepted or defeated, referencing rule types and attack relations.""")
    ])
    return response.content.strip()


# ─────────────────────────────────────────────
# AGENT FUNCTION
# ─────────────────────────────────────────────

def evaluator_agent(state: ArgumentationState) -> dict:
    """
    Evaluator:
    - Builds attack graph from all_arguments and attack_relations
    - Runs ASPIC+ semantics to compute accepted/defeated sets
    - Generates LLM explanation of the outcome
    """
    all_arguments = state["all_arguments"]
    attack_relations = state["attack_relations"]

    if not all_arguments:
        print("[Evaluator] No arguments to evaluate")
        return {
            "accepted_arguments": [],
            "defeated_arguments": [],
            "defeat_trace": [],
        }

    # Build attack graph
    G = build_attack_graph(all_arguments, attack_relations)

    # Run ASPIC+ semantics
    accepted, defeated, trace = compute_accepted_arguments(G, all_arguments)

    # Generate LLM explanation
    explanation = _generate_evaluation_explanation(accepted, defeated, trace)

    print(f"[Evaluator] Accepted  : {[a.id for a in accepted]}")
    print(f"[Evaluator] Defeated  : {[a.id for a in defeated]}")
    print(f"[Evaluator] Explanation: {explanation}")

    return {
        "accepted_arguments": accepted,
        "defeated_arguments": defeated,
        "defeat_trace": trace,
    }