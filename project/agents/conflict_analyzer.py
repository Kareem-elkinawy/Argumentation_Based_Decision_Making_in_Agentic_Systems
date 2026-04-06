import json
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from state import ArgumentationState
from argumentation.conflict_detector import detect_conflicts
from argumentation.attack_graph import build_attack_graph, get_graph_summary
from argumentation.argument import Argument
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model="llama-3.1-8b-instant", max_tokens=500)


# ─────────────────────────────────────────────
# LLM CONFLICT SUMMARY
# ─────────────────────────────────────────────

def _generate_conflict_summary(
    attack_relations: list,
    all_arguments: list[Argument]
) -> str:
    """Use LLM to summarize the detected conflicts."""
    if not attack_relations:
        return "No conflicts detected between arguments."

    arg_map = {arg.id: arg for arg in all_arguments}
    conflict_lines = []
    for attacker_id, target_id in attack_relations:
        attacker = arg_map.get(attacker_id)
        target = arg_map.get(target_id)
        if attacker and target:
            conflict_lines.append(
                f"- {attacker_id} ({attacker.rule_type}, {attacker.claim}) "
                f"attacks {target_id} ({target.rule_type}, {target.claim}): "
                f"'{attacker.description}' vs '{target.description}'"
            )

    conflicts_text = "\n".join(conflict_lines)

    response = llm.invoke([
        SystemMessage(content="You are an AI compliance analyst summarizing argument conflicts."),
        HumanMessage(content=f"""The following attack relations were detected:
{conflicts_text}

Write a concise 2-3 sentence summary of the nature of these conflicts 
and why they matter for the deployment decision.""")
    ])
    return response.content.strip()


# ─────────────────────────────────────────────
# AGENT FUNCTION
# ─────────────────────────────────────────────

def conflict_analyzer_agent(state: ArgumentationState) -> dict:
    """
    Conflict Analyzer:
    - Merges all 4 rounds of arguments
    - Builds attack graph
    - Detects all attack relations
    - Generates LLM conflict summary
    """
    # Merge all rounds
    permit_arguments = state["permit_arguments"]
    deny_arguments = state["deny_arguments"]
    rebuttal_arguments = state["rebuttal_arguments"]
    counter_rebuttal_arguments = state["counter_rebuttal_arguments"]

    all_arguments = (
        permit_arguments +
        deny_arguments +
        rebuttal_arguments +
        counter_rebuttal_arguments
    )

    if not all_arguments:
        print("[Conflict Analyzer] No arguments to analyze")
        return {
            "all_arguments": [],
            "attack_relations": [],
        }

    # Separate by type for conflict detector
    strict_args = [a for a in all_arguments if a.rule_type == "strict"]
    defeasible_args = [a for a in all_arguments if a.rule_type == "defeasible"]
    exception_args = [a for a in all_arguments if a.rule_type == "exception"]

    # Detect conflicts
    attack_relations = detect_conflicts(strict_args, defeasible_args, exception_args)

    # Build attack graph
    G = build_attack_graph(all_arguments, attack_relations)
    summary = get_graph_summary(G)

    # Generate LLM summary
    conflict_summary = _generate_conflict_summary(attack_relations, all_arguments)

    print(f"[Conflict Analyzer] Total arguments : {summary['total_arguments']}")
    print(f"[Conflict Analyzer] Total attacks   : {summary['total_attacks']}")
    print(f"[Conflict Analyzer] Unattacked      : {summary['unattacked']}")
    print(f"[Conflict Analyzer] Summary: {conflict_summary}")

    return {
        "all_arguments": all_arguments,
        "attack_relations": attack_relations,
    }