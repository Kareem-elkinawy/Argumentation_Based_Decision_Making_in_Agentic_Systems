from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from state import ArgumentationState
from argumentation.conflict_detector import detect_conflicts
from argumentation.attack_graph import build_attack_graph, get_graph_summary
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model="llama-3.1-8b-instant", max_tokens=400)


# ─────────────────────────────────────────────
# LLM SUMMARY
# ─────────────────────────────────────────────

def _generate_conflict_summary(attack_relations: list, all_arguments: list) -> str:
    """Use LLM to generate a natural language summary of detected conflicts."""
    if not attack_relations:
        return "No conflicts detected between arguments."

    arg_map = {arg.id: arg for arg in all_arguments}
    conflict_descriptions = []
    for attacker_id, target_id in attack_relations:
        attacker = arg_map.get(attacker_id)
        target = arg_map.get(target_id)
        if attacker and target:
            conflict_descriptions.append(
                f"- {attacker_id} ({attacker.rule_type}, {attacker.claim}) "
                f"attacks {target_id} ({target.rule_type}, {target.claim}): "
                f"'{attacker.description}' vs '{target.description}'"
            )

    conflicts_text = "\n".join(conflict_descriptions)

    prompt = f"""You are an AI compliance analyst reviewing argument conflicts.

The following attack relations were detected:
{conflicts_text}

Write a concise 2-3 sentence summary describing the nature of these conflicts and why they matter for the deployment decision."""

    response = llm.invoke([HumanMessage(content=prompt)])
    return response.content.strip()


# ─────────────────────────────────────────────
# AGENT FUNCTION
# ─────────────────────────────────────────────

def conflict_analyzer_agent(state: ArgumentationState) -> dict:
    """
    Conflict Analyzer agent: detects and structures all argument conflicts.
    - Merges permit and deny arguments
    - Runs conflict detector to find attack relations
    - Builds attack graph
    - Generates LLM summary of conflicts
    - Returns all_arguments, attack_relations to state
    """
    permit_arguments = state["permit_arguments"]
    deny_arguments = state["deny_arguments"]

    # Separate by rule type for conflict detector
    all_arguments = permit_arguments + deny_arguments

    strict_args = [a for a in all_arguments if a.rule_type == "strict"]
    defeasible_args = [a for a in all_arguments if a.rule_type == "defeasible"]
    exception_args = [a for a in all_arguments if a.rule_type == "exception"]

    # Detect conflicts
    attack_relations = detect_conflicts(strict_args, defeasible_args, exception_args)

    # Build attack graph
    G = build_attack_graph(all_arguments, attack_relations)
    summary = get_graph_summary(G)

    # Generate LLM conflict summary
    conflict_summary = _generate_conflict_summary(attack_relations, all_arguments)

    print(f"[Conflict Analyzer] Total arguments : {summary['total_arguments']}")
    print(f"[Conflict Analyzer] Total attacks   : {summary['total_attacks']}")
    print(f"[Conflict Analyzer] Unattacked      : {summary['unattacked']}")
    print(f"[Conflict Analyzer] Summary: {conflict_summary}")

    return {
        "all_arguments": all_arguments,
        "attack_relations": attack_relations,
    }