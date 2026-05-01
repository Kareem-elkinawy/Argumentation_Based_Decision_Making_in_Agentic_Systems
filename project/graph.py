from langgraph.graph import StateGraph, END
from state import ArgumentationState
from agents.extractor import extractor_agent
from agents.advocate_a import advocate_a_agent
from agents.advocate_b import advocate_b_agent
from agents.critic_a import critic_a_agent
from agents.critic_b import critic_b_agent
from agents.judge import judge_agent


def build_graph():
    graph = StateGraph(ArgumentationState)

    # Nodes
    graph.add_node("extractor", extractor_agent)
    graph.add_node("advocate_a", advocate_a_agent)
    graph.add_node("advocate_b", advocate_b_agent)
    graph.add_node("critic_a", critic_a_agent)
    graph.add_node("critic_b", critic_b_agent)
    graph.add_node("judge", judge_agent)

    graph.set_entry_point("extractor")

    # Round 1: parallel advocates
    graph.add_edge("extractor", "advocate_a")
    graph.add_edge("extractor", "advocate_b")

    # Round 2: parallel critics
    # Each critic needs BOTH advocates' arguments to be done before it runs
    # (critic_a attacks option_b_arguments, critic_b attacks option_a_arguments).
    # LangGraph fan-in: a node runs only after all its predecessors complete.
    graph.add_edge("advocate_a", "critic_a")
    graph.add_edge("advocate_b", "critic_a")
    graph.add_edge("advocate_a", "critic_b")
    graph.add_edge("advocate_b", "critic_b")

    # Both critics → judge
    graph.add_edge("critic_a", "judge")
    graph.add_edge("critic_b", "judge")

    graph.add_edge("judge", END)

    return graph.compile()


app = build_graph()
