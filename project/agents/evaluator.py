from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from state import ArgumentationState
from argumentation.attack_graph import build_attack_graph
from argumentation.semantics import compute_accepted_arguments
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model="llama-3.1-8b-instant", max_tokens=400)


# ─────────────────────────────────────────────
# LLM EXPLANATION
# ─────────────────────────────────────────────

def _generate_evaluation_explanation(
    accepted: list,
    defeated: list,
    trace: list
) -> str:
    """Use LLM to explain the outcome of the argument evaluation."""
    accepted_desc = [f"{a.id} ({a.rule_type}, {a.claim}): {a.description}" for a in accepted]
    defeated_desc = [f"{a.id} ({a.rule_type}, {a.claim}): {a.description}" for a in defeated]
    trace_desc = [f"- [{e['step']}] {e['argument']} → {e['result']}: {e['reason']}" for e in trace]

    prompt = f"""You are an AI compliance evaluator explaining an argument evaluation outcome.

Accepted arguments:
{chr(10).join(accepted_desc) if accepted_desc else 'None'}

Defeated arguments:
{chr(10).join(defeated_desc) if defeated_desc else 'None'}

Defeat trace:
{chr(10).join(trace_desc)}

Write a concise 2-3 sentence explanation of why these arguments were accepted or defeated, 
referencing the rule types and attack relations."""

    response = llm.invoke([HumanMessage(content=prompt)])
    return response.content.strip()


# ─────────────────────────────────────────────
# AGENT FUNCTION
# ─────────────────────────────────────────────

def evaluator_agent(state: ArgumentationState) -> dict:
    """
    Evaluator agent: computes accepted and defeated arguments using ASPIC+ semantics.
    - Builds attack graph from all_arguments and attack_relations
    - Runs semantics to compute accepted/defeated sets
    - Generates LLM explanation of the evaluation outcome
    - Returns accepted_arguments, defeated_arguments, defeat_trace to state
    """
    all_arguments = state["all_arguments"]
    attack_relations = state["attack_relations"]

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