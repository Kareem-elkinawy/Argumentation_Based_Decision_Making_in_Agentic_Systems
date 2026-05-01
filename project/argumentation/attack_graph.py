import networkx as nx
from argumentation.argument import Argument


def build_attack_graph(
    arguments: list,
    attack_relations: list,
    synthetic_attack_nodes: list = None,
) -> nx.DiGraph:
    """
    Build a directed attack graph.

    Nodes = argument ids AND synthetic attack-node ids.
    Edges = (attacker_id, target_id).

    Synthetic attack nodes (one per Critic-generated Attack) are treated as
    first-class graph nodes. They have no incoming edges and so are accepted
    automatically by grounded semantics, defeating their target arguments.
    """
    G = nx.DiGraph()

    # Add argument nodes (real)
    for arg in arguments:
        G.add_node(arg.id, **{
            "node_type": "argument",
            "claim": arg.claim,
            "dimension": arg.dimension,
            "support": arg.support,
            "reasoning": arg.reasoning,
            "status": arg.status,
        })

    # Add synthetic attack nodes (one per Critic Attack object)
    if synthetic_attack_nodes:
        for n in synthetic_attack_nodes:
            G.add_node(n["id"], **{
                "node_type": "attack",
                "attacker": n["attacker"],
                "attack_type": n["attack_type"],
                "counter_support": n["counter_support"],
                "reasoning": n["reasoning"],
                "target": n["target"],
                "status": "undecided",
            })

    for attacker_id, target_id in attack_relations:
        G.add_edge(attacker_id, target_id)

    return G


def get_attackers(G: nx.DiGraph, arg_id: str) -> list:
    """Return all node ids that attack the given node."""
    return list(G.predecessors(arg_id))


def get_targets(G: nx.DiGraph, arg_id: str) -> list:
    """Return all node ids the given node attacks."""
    return list(G.successors(arg_id))


def is_attacked(G: nx.DiGraph, arg_id: str) -> bool:
    """Return True if the node has at least one incoming attack edge."""
    return len(get_attackers(G, arg_id)) > 0


def get_unattacked_arguments(G: nx.DiGraph) -> list:
    """Return all node ids with no incoming attack edges."""
    return [node for node in G.nodes if not is_attacked(G, node)]


def get_graph_summary(G: nx.DiGraph) -> dict:
    """Return a summary of the graph for logging and tracing."""
    arg_nodes = [n for n, d in G.nodes(data=True) if d.get("node_type") == "argument"]
    atk_nodes = [n for n, d in G.nodes(data=True) if d.get("node_type") == "attack"]
    return {
        "total_arguments": len(arg_nodes),
        "total_attack_nodes": len(atk_nodes),
        "total_attacks": G.number_of_edges(),
        "unattacked": get_unattacked_arguments(G),
        "nodes": list(G.nodes),
        "edges": list(G.edges),
    }
