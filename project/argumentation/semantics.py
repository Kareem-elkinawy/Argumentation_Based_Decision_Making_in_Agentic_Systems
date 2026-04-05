import networkx as nx
from argumentation.argument import Argument
from argumentation.attack_graph import get_attackers, get_unattacked_arguments


# ─────────────────────────────────────────────
# DEFEAT COMPUTATION
# ─────────────────────────────────────────────

def compute_accepted_arguments(
    G: nx.DiGraph,
    arguments: list[Argument]
) -> tuple[list[Argument], list[Argument], list[dict]]:
    arg_map = {arg.id: arg for arg in arguments}
    status: dict[str, str] = {arg.id: "undecided" for arg in arguments}
    trace: list[dict] = []

    # ── Step 1: Accept unattacked arguments ──
    for arg_id in get_unattacked_arguments(G):
        status[arg_id] = "accepted"
        trace.append({
            "step": "unattacked",
            "argument": arg_id,
            "result": "accepted",
            "reason": "No attackers"
        })

    # ── Step 2: Strict defeats defeasible ──
    for arg in arguments:
        if arg.rule_type == "strict" and status[arg.id] == "accepted":
            for target_id in G.successors(arg.id):
                target = arg_map[target_id]
                if target.rule_type in ("defeasible", "exception"):
                    status[target_id] = "defeated"
                    trace.append({
                        "step": "strict_defeat",
                        "argument": target_id,
                        "result": "defeated",
                        "reason": f"Defeated by strict argument {arg.id}"
                    })

    # ── Step 2b: Exception defeats its designated defeasible target ──
    for arg in arguments:
        if arg.rule_type == "exception":
            for target_id in G.successors(arg.id):
                target = arg_map[target_id]
                if target.rule_type == "defeasible" and status[target_id] == "undecided":
                    status[arg.id] = "accepted"
                    status[target_id] = "defeated"
                    trace.append({
                        "step": "exception_defeat",
                        "argument": target_id,
                        "result": "defeated",
                        "reason": f"Defeated by exception argument {arg.id}"
                    })
                    trace.append({
                        "step": "exception_accepted",
                        "argument": arg.id,
                        "result": "accepted",
                        "reason": f"Exception argument defeats its designated target {target_id}"
                    })

    # ── Step 3: Iterative propagation ──
    changed = True
    iteration = 0
    while changed:
        changed = False
        iteration += 1

        for arg_id, current_status in list(status.items()):
            if current_status != "undecided":
                continue

            attackers = get_attackers(G, arg_id)
            attacker_statuses = [status[a] for a in attackers]

            if all(s == "defeated" for s in attacker_statuses):
                status[arg_id] = "accepted"
                trace.append({
                    "step": f"propagation_iter_{iteration}",
                    "argument": arg_id,
                    "result": "accepted",
                    "reason": f"All attackers defeated: {attackers}"
                })
                changed = True

            elif any(s == "accepted" for s in attacker_statuses):
                status[arg_id] = "defeated"
                trace.append({
                    "step": f"propagation_iter_{iteration}",
                    "argument": arg_id,
                    "result": "defeated",
                    "reason": f"Attacked by accepted argument: {[a for a in attackers if status[a] == 'accepted']}"
                })
                changed = True

    # ── Finalize ──
    for arg in arguments:
        arg.status = status[arg.id]

    accepted = [arg for arg in arguments if arg.status == "accepted"]
    defeated = [arg for arg in arguments if arg.status == "defeated"]

    return accepted, defeated, trace