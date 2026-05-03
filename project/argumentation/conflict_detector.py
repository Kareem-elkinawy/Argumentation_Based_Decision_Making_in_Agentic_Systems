from argumentation.argument import Argument, Attack


# Minimum criterion-relevance gap required for a cross-side preference attack to fire.
PREFERENCE_THRESHOLD = 0.10


def build_attacks(
    constructive_arguments: list,
    opposing_claims: list,
    arg_relevance: dict,
    opp_relevance: dict,
    decision_criterion: str,
    threshold: float = PREFERENCE_THRESHOLD,
) -> tuple:
    """
    Derive the attack graph deterministically from criterion-relevance scores.

    Single attack type:

      preference — cross-side attack between constructive arguments.
        For every (attacker, target) on opposite sides, if
            attacker.criterion_relevance > target.criterion_relevance + threshold
        then attacker → target with strength = attacker.criterion_relevance.

    Opposing claims are NOT attackers in the graph. They exist as nodes (so they
    appear in the visualization and breakdowns) but their effect on the verdict
    is via direct negative score contribution to their target side, not via
    edges. See judge_agent.

    Inputs:
      - constructive_arguments: Argument list with argument_role="constructive".
      - opposing_claims: Argument list with argument_role="opposing".
      - arg_relevance, opp_relevance: {id: float in [0,1]}.

    Returns:
      - attacks: list of Attack instances.
      - attack_relations: list of (attacker_id, target_id) tuples.
    """
    attacks: list = []
    attack_relations: list = []
    counter = 1

    for attacker in constructive_arguments:
        a_rel = arg_relevance.get(attacker.id, 0.0)
        for target in constructive_arguments:
            if attacker.id == target.id:
                continue
            if attacker.claim == target.claim:
                continue  # same side
            t_rel = arg_relevance.get(target.id, 0.0)
            if a_rel > t_rel + threshold:
                atk = Attack(
                    id=f"ATK_{counter:03d}",
                    attacker_id=attacker.id,
                    target_argument_id=target.id,
                    attack_type="preference",
                    strength=a_rel,
                    label=(
                        f"{attacker.id} ({attacker.dimension}, rel={a_rel:.2f}) preferred over "
                        f"{target.id} ({target.dimension}, rel={t_rel:.2f}) on criterion "
                        f"'{decision_criterion}'"
                    ),
                )
                attacks.append(atk)
                attack_relations.append((attacker.id, target.id))
                counter += 1

    return attacks, attack_relations


def build_synthetic_nodes_from_attacks(
    attacks: list, opposing_claims: list, args_by_id: dict
) -> list:
    """
    Produce the synthetic-node descriptors that build_attack_graph expects.

    Constructive arguments and opposing claims are already real nodes; we don't add
    synthetic ones for them. Attack edges connect those real nodes directly, so we
    return an empty list. Kept as a hook in case we later want attack-as-node modeling.
    """
    return []