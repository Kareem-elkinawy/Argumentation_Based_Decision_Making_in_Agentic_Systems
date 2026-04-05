from langgraph.graph import StateGraph, END
from state import ArgumentationState
from agents.proposer import proposer_agent
from agents.critic import critic_agent
from agents.conflict_analyzer import conflict_analyzer_agent
from agents.evaluator import evaluator_agent
from agents.decision import decision_agent


# ─────────────────────────────────────────────
# CONDITIONAL ROUTING
# ─────────────────────────────────────────────

def check_conflicts_exist(state: ArgumentationState) -> str:
    """
    Route to evaluator if conflicts exist, skip to decision if none.
    Called after conflict_analyzer node.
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
    graph.add_node("conflict_analyzer", conflict_analyzer_agent)
    graph.add_node("evaluator", evaluator_agent)
    graph.add_node("decision", decision_agent)

    # Linear edges
    graph.add_edge("proposer", "critic")
    graph.add_edge("critic", "conflict_analyzer")
    graph.add_edge("evaluator", "decision")
    graph.add_edge("decision", END)

    # Conditional routing from conflict_analyzer
    graph.add_conditional_edges(
        "conflict_analyzer",
        check_conflicts_exist,
        {
            "conflicts_found": "evaluator",
            "no_conflicts": "decision"
        }
    )

    # Entry point
    graph.set_entry_point("proposer")

    return graph.compile()


# Compiled app — imported by main.py
app = build_graph()