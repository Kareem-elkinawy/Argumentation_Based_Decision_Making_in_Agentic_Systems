import networkx as nx
from argumentation.argument import Argument
from argumentation.attack_graph import get_attackers, get_unattacked_arguments


def compute_accepted_arguments(
    G: nx.DiGraph,
    arguments: list,
) -> tuple:
    """
    Compute accepted and defeated arguments using Dung grounded semantics
    over a graph that contains BOTH argument nodes and synthetic attack nodes.

    Synthetic attack nodes (added by aggregate_critic_attacks) act as concrete
    attackers in the graph: they have no incoming edges, so step 1 accepts them
    automatically, and step 2 then defeats whichever argument they target.

    Step 1: Accept all unattacked nodes (arguments AND synthetic attack nodes).
    Step 2: Iterative propagation —
            accept if all attackers are defeated,
            defeat if any attacker is accepted.

    Status tracking covers all graph nodes, but only Argument objects get their
    status field updated and returned in the accepted/defeated lists.
    """
    arg_ids = {arg.id for arg in arguments}
    status: dict = {node: "undecided" for node in G.nodes}
    trace: list = []

    # Step 1: Accept unattacked nodes (this includes synthetic attack nodes,
    # which have no incoming edges by construction)
    for node_id in get_unattacked_arguments(G):
        status[node_id] = "accepted"
        node_kind = "argument" if node_id in arg_ids else "attack_node"
        trace.append({
            "step": "unattacked",
            "node": node_id,
            "kind": node_kind,
            "result": "accepted",
            "reason": "No incoming attacks",
        })

    # Step 2: Iterative propagation
    changed = True
    iteration = 0
    while changed:
        changed = False
        iteration += 1

        for node_id, current_status in list(status.items()):
            if current_status != "undecided":
                continue

            attackers = get_attackers(G, node_id)
            attacker_statuses = [status[a] for a in attackers]

            if all(s == "defeated" for s in attacker_statuses) and attackers:
                status[node_id] = "accepted"
                trace.append({
                    "step": f"propagation_iter_{iteration}",
                    "node": node_id,
                    "result": "accepted",
                    "reason": f"All attackers defeated: {attackers}",
                })
                changed = True

            elif any(s == "accepted" for s in attacker_statuses):
                status[node_id] = "defeated"
                trace.append({
                    "step": f"propagation_iter_{iteration}",
                    "node": node_id,
                    "result": "defeated",
                    "reason": (
                        f"Attacked by accepted: "
                        f"{[a for a in attackers if status[a] == 'accepted']}"
                    ),
                })
                changed = True

    # Finalize argument statuses (only Argument objects, not synthetic nodes)
    for arg in arguments:
        arg.status = status.get(arg.id, "undecided")

    accepted = [arg for arg in arguments if arg.status == "accepted"]
    defeated = [arg for arg in arguments if arg.status == "defeated"]

    return accepted, defeated, trace
