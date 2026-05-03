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

    Two attack types:

      1. preference — cross-side attack between constructive arguments.
         For every (attacker, target) on opposite sides, if
            attacker.criterion_relevance > target.criterion_relevance + threshold
         then attacker → target with strength = attacker.criterion_relevance.

      2. self_weakness — each opposing claim attacks EVERY constructive argument
         on its target side at full strength = opposing_claim.criterion_relevance.
         Semantically: "side X has weakness W" applies to side X's whole case,
         so every argument bears the full weight of that weakness. The survival
         formula's max-aggregation per target ensures the strongest arg survives
         while weaker (off-criterion) args may be defeated. If the target side
         has no constructive arguments, the opposing claim produces no edges.

    The opposing claim's entire effect on the verdict flows through the
    self_weakness edge. Opposing claims do NOT separately subtract from the
    side's total — see judge_agent.

    Inputs:
      - constructive_arguments: Argument list with argument_role="constructive".
      - opposing_claims: Argument list with argument_role="opposing"; opp.claim is
        the side it is AGAINST.
      - arg_relevance, opp_relevance: {id: float in [0,1]}.

    Returns:
      - attacks: list of Attack instances.
      - attack_relations: list of (attacker_id, target_id) tuples.
    """
    attacks: list = []
    attack_relations: list = []
    counter = 1

    # ── Rule 1: cross-side preference attacks ────────────────────────────────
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

    # ── Rule 2: self-weakness — each opp claim attacks EVERY same-side arg ──
    # The weakness applies to the side's whole case. Each argument on the target
    # side faces the opposing claim at full strength. The survival formula's
    # max-aggregation per target then determines which args fall (those with
    # base_strength < ~0.43 × max_attack will be defeated).
    for opp in opposing_claims:
        side_args = [a for a in constructive_arguments if a.claim == opp.claim]
        if not side_args:
            continue  # target side made no positive case → nothing to attack
        o_rel = opp_relevance.get(opp.id, 0.0)
        for target_arg in side_args:
            t_rel = arg_relevance.get(target_arg.id, 0.0)
            atk = Attack(
                id=f"ATK_{counter:03d}",
                attacker_id=opp.id,
                target_argument_id=target_arg.id,
                attack_type="self_weakness",
                strength=o_rel,
                label=(
                    f"{opp.id} ({opp.dimension}, rel={o_rel:.2f}) targets "
                    f"{target_arg.id} ({target_arg.dimension}, rel={t_rel:.2f}) of {opp.claim}"
                ),
            )
            attacks.append(atk)
            attack_relations.append((opp.id, target_arg.id))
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