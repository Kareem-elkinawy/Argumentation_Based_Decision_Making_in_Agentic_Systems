from langgraph.graph import StateGraph, END
from state import ArgumentationState
from agents.proposer import proposer_agent
from agents.critic import critic_agent
from agents.proposer_rebuttal import proposer_rebuttal_agent
from agents.critic_rebuttal import critic_rebuttal_agent
from agents.conflict_analyzer import conflict_analyzer_agent
from agents.evaluator import evaluator_agent
from agents.decision import decision_agent


# ─────────────────────────────────────────────
# CONDITIONAL ROUTING
# ─────────────────────────────────────────────

def check_deny_exists(state: ArgumentationState) -> str:
    """
    After Critic Round 1:
    If DENY arguments exist → proceed to rebuttal rounds
    If no DENY arguments → skip to conflict_analyzer directly
    """
    if state["deny_arguments"]:
        return "has_attacks"
    return "no_attacks"


def check_conflicts_exist(state: ArgumentationState) -> str:
    """
    After Conflict Analyzer:
    If attack relations exist → run evaluator
    If no attacks → skip to decision directly
    """
    if state["attack_relations"]:
        return "conflicts_found"
    return "no_conflicts"


# ─────────────────────────────────────────────
# GRAPH CONSTRUCTION
# ─────────────────────────────────────────────

def build_graph():
    graph = StateGraph(ArgumentationState)

    # Add nodes
    graph.add_node("proposer", proposer_agent)
    graph.add_node("critic", critic_agent)
    graph.add_node("proposer_rebuttal", proposer_rebuttal_agent)
    graph.add_node("critic_rebuttal", critic_rebuttal_agent)
    graph.add_node("conflict_analyzer", conflict_analyzer_agent)
    graph.add_node("evaluator", evaluator_agent)
    graph.add_node("decision", decision_agent)

    # Entry point
    graph.set_entry_point("proposer")

    # Proposer → Critic (always)
    graph.add_edge("proposer", "critic")

    # Critic → conditional routing
    graph.add_conditional_edges(
        "critic",
        check_deny_exists,
        {
            "has_attacks": "proposer_rebuttal",
            "no_attacks": "conflict_analyzer"
        }
    )

    # Rebuttal rounds → conflict analyzer
    graph.add_edge("proposer_rebuttal", "critic_rebuttal")
    graph.add_edge("critic_rebuttal", "conflict_analyzer")

    # Conflict analyzer → conditional routing
    graph.add_conditional_edges(
        "conflict_analyzer",
        check_conflicts_exist,
        {
            "conflicts_found": "evaluator",
            "no_conflicts": "decision"
        }
    )

    # Evaluator → Decision → END
    graph.add_edge("evaluator", "decision")
    graph.add_edge("decision", END)

    return graph.compile()


# Compiled app
app = build_graph()