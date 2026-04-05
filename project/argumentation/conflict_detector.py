from argumentation.argument import Argument


# ─────────────────────────────────────────────
# REBUTTING ATTACKS (scope-based)
# ─────────────────────────────────────────────

def _build_rebutting_attacks(
    permit_args: list[Argument],
    deny_args: list[Argument]
) -> list[tuple[str, str]]:
    """
    Build rebutting attacks between PERMIT and DENY arguments.
    Only arguments of the same scope attack each other.
    Strict arguments cannot be attacked by defeasible arguments.
    """
    attacks = []

    for permit_arg in permit_args:
        for deny_arg in deny_args:

            # Only attack if same scope
            if permit_arg.scope != deny_arg.scope:
                continue

            # DENY always attacks PERMIT
            attacks.append((deny_arg.id, permit_arg.id))

            # PERMIT attacks DENY only if:
            # target is defeasible OR attacker is strict
            if deny_arg.rule_type == "defeasible" or permit_arg.rule_type == "strict":
                attacks.append((permit_arg.id, deny_arg.id))

    return attacks


# ─────────────────────────────────────────────
# EXCEPTION ATTACKS (targeted)
# ─────────────────────────────────────────────

def _build_exception_attacks(
    exception_args: list[Argument],
    all_args: list[Argument]
) -> list[tuple[str, str]]:
    """
    Exception arguments attack the specific defeasible argument
    whose rule_id matches the exception's attacks_rule field.
    Exceptions never attack strict arguments.
    """
    from rules import EXCEPTION_RULES

    attacks_rule_map = {
        rule["id"]: rule.get("attacks_rule")
        for rule in EXCEPTION_RULES
    }

    attacks = []
    for exc_arg in exception_args:
        target_rule_id = attacks_rule_map.get(exc_arg.rule_id)
        if not target_rule_id:
            continue
        for target_arg in all_args:
            if target_arg.rule_type == "strict":
                continue
            if target_arg.rule_id == target_rule_id:
                attacks.append((exc_arg.id, target_arg.id))

    return attacks


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def detect_conflicts(
    strict_args: list[Argument],
    defeasible_args: list[Argument],
    exception_args: list[Argument]
) -> list[tuple[str, str]]:
    """
    Detect all attack relations between arguments.
    1. Separate into PERMIT and DENY groups
    2. Build scope-based rebutting attacks
    3. Build targeted exception attacks
    4. Deduplicate and return
    """
    all_args = strict_args + defeasible_args + exception_args

    permit_args = [a for a in all_args if a.claim == "PERMIT"]
    deny_args = [a for a in all_args if a.claim == "DENY"]

    rebutting = _build_rebutting_attacks(permit_args, deny_args)
    undercutting = _build_exception_attacks(exception_args, all_args)

    all_attacks = list(set(rebutting + undercutting))

    # Attach attacks to argument objects for traceability
    attack_map: dict[str, list[str]] = {}
    for attacker_id, target_id in all_attacks:
        attack_map.setdefault(attacker_id, []).append(target_id)

    for arg in all_args:
        arg.attacks = attack_map.get(arg.id, [])

    return all_attacks