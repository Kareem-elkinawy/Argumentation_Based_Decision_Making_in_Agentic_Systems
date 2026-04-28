from langgraph.graph import StateGraph, END
from state import ArgumentationState
from agents.proposer import proposer_agent
from agents.critic import critic_agent
from agents.proposer_rebuttal import proposer_rebuttal_agent
from agents.critic_rebuttal import critic_rebuttal_agent
from agents.judge import judge_agent
from agents.rule_generator import rule_generator_agent

# ─────────────────────────────────────────────
# CONDITIONAL ROUTING
# ─────────────────────────────────────────────

def check_deny_exists(state: ArgumentationState) -> str:
    """
    After Critic Round 1:
    If DENY arguments exist → proceed to rebuttal rounds
    If no DENY arguments → skip directly to judge
    """
    if state["deny_arguments"]:
        return "has_attacks"
    return "no_attacks"


# ─────────────────────────────────────────────
# GRAPH CONSTRUCTION
# ─────────────────────────────────────────────

def build_graph():
    graph = StateGraph(ArgumentationState)

    # Add nodes
    graph.add_node("rule_generator", rule_generator_agent)
    graph.add_node("proposer", proposer_agent)
    graph.add_node("critic", critic_agent)
    graph.add_node("proposer_rebuttal", proposer_rebuttal_agent)
    graph.add_node("critic_rebuttal", critic_rebuttal_agent)
    graph.add_node("judge", judge_agent)

    # Entry point
    graph.set_entry_point("rule_generator")
    graph.add_edge("rule_generator", "proposer")              # ← new edge

    # Proposer → Critic (always)
    graph.add_edge("proposer", "critic")

    # Critic → conditional routing
    graph.add_conditional_edges(
        "critic",
        check_deny_exists,
        {
            "has_attacks": "proposer_rebuttal",
            "no_attacks": "judge"
        }
    )

    # Rebuttal rounds → judge
    graph.add_edge("proposer_rebuttal", "critic_rebuttal")
    graph.add_edge("critic_rebuttal", "judge")

    # Judge → END
    graph.add_edge("judge", END)

    return graph.compile()


# Compiled app
app = build_graph()