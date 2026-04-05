import networkx as nx
from argumentation.argument import Argument


# ─────────────────────────────────────────────
# GRAPH CONSTRUCTION
# ─────────────────────────────────────────────

def build_attack_graph(
    arguments: list[Argument],
    attack_relations: list[tuple[str, str]]
) -> nx.DiGraph:
    """
    Build a directed attack graph.
    Nodes = arguments, Edges = attack relations (attacker -> target).
    """
    G = nx.DiGraph()

    for arg in arguments:
        G.add_node(arg.id, **{
            "rule_id": arg.rule_id,
            "rule_type": arg.rule_type,
            "claim": arg.claim,
            "support": arg.support,
            "description": arg.description,
            "status": arg.status,
        })

    for attacker_id, target_id in attack_relations:
        G.add_edge(attacker_id, target_id)

    return G


# ─────────────────────────────────────────────
# GRAPH QUERY FUNCTIONS
# ─────────────────────────────────────────────

def get_attackers(G: nx.DiGraph, arg_id: str) -> list[str]:
    """Return all argument ids that attack the given argument."""
    return list(G.predecessors(arg_id))


def get_targets(G: nx.DiGraph, arg_id: str) -> list[str]:
    """Return all argument ids that the given argument attacks."""
    return list(G.successors(arg_id))


def is_attacked(G: nx.DiGraph, arg_id: str) -> bool:
    """Return True if the argument has at least one attacker."""
    return len(get_attackers(G, arg_id)) > 0


def get_unattacked_arguments(G: nx.DiGraph) -> list[str]:
    """Return all argument ids with no incoming attack edges."""
    return [node for node in G.nodes if not is_attacked(G, node)]


def get_graph_summary(G: nx.DiGraph) -> dict:
    """Return a summary of the graph for logging and tracing."""
    return {
        "total_arguments": G.number_of_nodes(),
        "total_attacks": G.number_of_edges(),
        "unattacked": get_unattacked_arguments(G),
        "nodes": list(G.nodes),
        "edges": list(G.edges),
    }