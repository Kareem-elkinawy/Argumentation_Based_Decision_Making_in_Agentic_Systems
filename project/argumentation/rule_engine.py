from argumentation.argument import Argument
from rules import STRICT_RULES, DEFEASIBLE_RULES, EXCEPTION_RULES


# ─────────────────────────────────────────────
# CONDITION EVALUATION
# ─────────────────────────────────────────────

def _evaluate_condition(profile: dict, condition: dict) -> bool:
    attr = condition["attribute"]
    op = condition["operator"]
    val = condition["value"]
    profile_val = profile.get(attr)

    if profile_val is None:
        return False

    if op == "eq":   return profile_val == val
    elif op == "neq": return profile_val != val
    elif op == "gt":  return profile_val > val
    elif op == "lt":  return profile_val < val
    elif op == "gte": return profile_val >= val
    elif op == "lte": return profile_val <= val
    elif op == "in":  return profile_val in val
    else:
        raise ValueError(f"Unknown operator: {op}")


def _all_conditions_met(profile: dict, rule: dict) -> bool:
    return all(_evaluate_condition(profile, cond) for cond in rule["conditions"])


# ─────────────────────────────────────────────
# ARGUMENT CONSTRUCTION
# ─────────────────────────────────────────────

def _build_argument(rule: dict, profile: dict, index: int) -> Argument:
    support = {
        cond["attribute"]: profile[cond["attribute"]]
        for cond in rule["conditions"]
        if cond["attribute"] in profile
    }
    return Argument(
        id=f"ARG_{rule['id']}_{index:03d}",
        rule_id=rule["id"],
        rule_type=rule["type"],
        claim=rule["claim"],
        scope=rule["scope"],
        support=support,
        description=rule["description"],
    )


# ─────────────────────────────────────────────
# VALIDATION — match LLM premises to a rule
# ─────────────────────────────────────────────

def validate_argument(claim: str, premises: dict, profile: dict, rule_type_filter: list = None) -> Argument | None:
    """
    Validate an LLM-constructed argument against the rule set.
    Tries to find a rule whose conditions match the given premises and profile.
    Returns a validated Argument if a match is found, None otherwise.

    Args:
        claim: "PERMIT" or "DENY"
        premises: dict of attribute=value pairs the LLM reasoned from
        profile: full deployment profile
        rule_type_filter: list of rule types to search ["strict", "defeasible", "exception"]
    """
    all_rules = STRICT_RULES + DEFEASIBLE_RULES + EXCEPTION_RULES

    for i, rule in enumerate(all_rules):
        # Filter by claim
        if rule["claim"] != claim:
            continue

        # Filter by rule type if specified
        if rule_type_filter and rule["type"] not in rule_type_filter:
            continue

        # Check if all rule conditions are met by the profile
        if not _all_conditions_met(profile, rule):
            continue

        # Check if at least one premise attribute matches a rule condition attribute
        rule_attributes = {cond["attribute"] for cond in rule["conditions"]}
        premise_attributes = set(premises.keys())
        if not rule_attributes.intersection(premise_attributes):
            continue

        # Match found — build and return validated argument
        return _build_argument(rule, profile, i)

    return None


# ─────────────────────────────────────────────
# DIRECT EVALUATION (used for validation layer)
# ─────────────────────────────────────────────

def evaluate_strict_rules(profile: dict) -> list[Argument]:
    triggered = []
    for i, rule in enumerate(STRICT_RULES):
        if _all_conditions_met(profile, rule):
            triggered.append(_build_argument(rule, profile, i))
    return triggered


def evaluate_defeasible_rules(profile: dict) -> list[Argument]:
    triggered = []
    for i, rule in enumerate(DEFEASIBLE_RULES):
        if _all_conditions_met(profile, rule):
            triggered.append(_build_argument(rule, profile, i))
    return triggered


def evaluate_exception_rules(profile: dict, target_rule_ids: list[str] = None) -> list[Argument]:
    """
    Evaluate exception rules.
    If target_rule_ids provided, only return exceptions that target those rules.
    This ensures exceptions only fire as responses to actual attacks.
    """
    triggered = []
    for i, rule in enumerate(EXCEPTION_RULES):
        if target_rule_ids and rule.get("attacks_rule") not in target_rule_ids:
            continue
        if _all_conditions_met(profile, rule):
            triggered.append(_build_argument(rule, profile, i))
    return triggered


def evaluate_all_rules(profile: dict) -> tuple[list[Argument], list[Argument], list[Argument]]:
    strict = evaluate_strict_rules(profile)
    defeasible = evaluate_defeasible_rules(profile)
    exceptions = evaluate_exception_rules(profile)
    return strict, defeasible, exceptions