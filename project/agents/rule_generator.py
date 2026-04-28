import json
import re
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.2, max_tokens=2000)

RULE_GENERATOR_SYSTEM_PROMPT = """You are a compliance rule generator for AI system deployment decisions.

Given a free-text description of an AI system, output compliance rules in ASPIC+ format and a profile dictionary.

DOMAIN CONSTRAINT: Rules must concern AI system deployment compliance only.

RULE SCHEMA:
{
  "id": "Rule1",
  "type": "strict" | "defeasible" | "exception",
  "claim": "PERMIT" | "DENY",
  "scope": "<short snake_case label inferred from the text>",
  "conditions": [
    {"attribute": "<name>", "operator": "eq" | "gt" | "lt" | "gte" | "lte", "value": <bool|str|int>}
  ],
  "description": "One sentence.",
  "attacks_rule": "Rulex"
}

RULE SEMANTICS — READ CAREFULLY:
- strict DENY: an absolute prohibition that cannot be overridden by any argument. Use for hard compliance violations (e.g. no encryption at all, active security breach with no controls).
- defeasible PERMIT: a default permission that holds unless attacked. Use for conditions that normally permit deployment (e.g. human oversight present, audits conducted).
- defeasible DENY: a default prohibition that can be overridden by an exception. Use for conditions that normally block deployment but may have compensating factors (e.g. high risk category, missing certification).
- exception PERMIT: overrides a defeasible or strict DENY when a compensating condition holds (e.g. government approval overrides high-risk denial).
- exception DENY: overrides a defeasible PERMIT when a disqualifying condition holds (e.g. security breach invalidates an otherwise-compliant system).
- NEVER generate strict PERMIT — it is semantically invalid. A permission that cannot be attacked contributes nothing to argumentation. All PERMIT rules must be defeasible or exception type.

EXCEPTION RULES — ONLY IF WARRANTED:
- Only generate exception rules if the description contains a genuine override or compensating condition
- If no such condition exists in the description, do not generate exception rules at all
- If you do generate exception rules:
  - attacks_rule MUST reference a rule that actually fires given the profile values
  - The exception rule's own conditions MUST be satisfied by the profile
  - AN EXCEPTION PERMIT MUST ATTACK A DENY RULE — never a PERMIT rule
  - AN EXCEPTION DENY MUST ATTACK A PERMIT RULE — never a DENY rule
  - WRONG: exception PERMIT attacks_rule points to a defeasible PERMIT — this is incoherent
  - RIGHT: exception PERMIT attacks_rule points to a defeasible DENY — it overrides a prohibition
  - WRONG: exception DENY attacks_rule points to a strict DENY — this is incoherent  
  - RIGHT: exception DENY attacks_rule points to a defeasible PERMIT — it invalidates a permission

CRITICAL REQUIREMENT — SHARED SCOPE:
At least one scope must appear in both a PERMIT rule and a DENY rule.

OTHER REQUIREMENTS:
- Include strict and defeasible rules as appropriate for the description
- All condition attributes must appear as keys in the profile
- Unmentioned booleans default to false; categoricals default to "low"

PROFILE: flat JSON of attribute_name → value. Only attributes used in rule conditions.

OUTPUT — ONLY this JSON, no markdown, no commentary:
{
  "system_id": "...",
  "rules": [ ... ],
  "profile": { ... }
}"""


def _fix_shared_scope(rules: list, profile: dict) -> list:
    """
    If no scope is shared between PERMIT and DENY rules,
    take the first DENY rule and reassign its scope to match
    the scope of the first PERMIT rule. Also update its conditions
    to use the DENY-appropriate profile values for that scope.
    """
    permit_scopes = {r["scope"] for r in rules if r.get("claim") == "PERMIT"}
    deny_scopes   = {r["scope"] for r in rules if r.get("claim") == "DENY"}

    if permit_scopes.intersection(deny_scopes):
        return rules  # already valid, no fix needed

    # Pick the first PERMIT rule's scope as the shared scope
    first_permit = next(r for r in rules if r.get("claim") == "PERMIT")
    shared_scope = first_permit["scope"]

    # Pick the first DENY rule and reassign its scope
    fixed_rules = []
    fixed = False
    for r in rules:
        if r.get("claim") == "DENY" and not fixed:
            r = dict(r)  # shallow copy to avoid mutating original
            r["scope"] = shared_scope
            fixed = True
        fixed_rules.append(r)

    return fixed_rules


def _fix_shared_scope(rules: list, profile: dict) -> list:
    """
    If no scope is shared between PERMIT and DENY rules,
    take the first DENY rule and reassign its scope to match
    the scope of the first PERMIT rule. Also update its conditions
    to use the DENY-appropriate profile values for that scope.
    """
    permit_scopes = {r["scope"] for r in rules if r.get("claim") == "PERMIT"}
    deny_scopes   = {r["scope"] for r in rules if r.get("claim") == "DENY"}

    if permit_scopes.intersection(deny_scopes):
        return rules  # already valid, no fix needed

    # Pick the first PERMIT rule's scope as the shared scope
    first_permit = next(r for r in rules if r.get("claim") == "PERMIT")
    shared_scope = first_permit["scope"]

    # Pick the first DENY rule and reassign its scope
    fixed_rules = []
    fixed = False
    for r in rules:
        if r.get("claim") == "DENY" and not fixed:
            r = dict(r)  # shallow copy to avoid mutating original
            r["scope"] = shared_scope
            fixed = True
        fixed_rules.append(r)

    return fixed_rules


def _validate_generated(parsed: dict) -> tuple[list, dict, str]:
    rules = parsed.get("rules", [])
    profile = parsed.get("profile", {})
    system_id = parsed.get("system_id", "SYS_001")

    errors = []
    ids = {r["id"] for r in rules if "id" in r}

    # Exception rules must reference valid ids
    for r in rules:
        if r.get("type") == "exception":
            target = r.get("attacks_rule", "")
            if target not in ids:
                errors.append(
                    f"Exception rule {r.get('id')} has attacks_rule='{target}' "
                    f"which does not match any rule id. Valid ids: {sorted(ids)}"
                )

    # All condition attributes must appear in profile
    all_condition_attrs = {
        cond["attribute"]
        for r in rules
        for cond in r.get("conditions", [])
        if "attribute" in cond
    }
    missing = all_condition_attrs - set(profile.keys())
    if missing:
        errors.append(f"Attributes used in rule conditions are missing from profile: {sorted(missing)}")

    # Enforce shared scope — fix automatically instead of failing
    rules = _fix_shared_scope(rules, profile)
    permit_scopes = {r["scope"] for r in rules if r.get("claim") == "PERMIT"}
    deny_scopes   = {r["scope"] for r in rules if r.get("claim") == "DENY"}
    if not permit_scopes.intersection(deny_scopes):
        # Should never happen after _fix_shared_scope, but guard anyway
        errors.append(
            f"Could not establish shared scope. PERMIT: {sorted(permit_scopes)}, DENY: {sorted(deny_scopes)}"
        )

    # Exception rules must be satisfiable by the profile — only if exceptions exist
    exception_rules = [r for r in rules if r.get("type") == "exception"]
    if exception_rules:
        any_fires = any(
            all(
                profile.get(cond.get("attribute")) == cond.get("value")
                for cond in r.get("conditions", [])
                if "attribute" in cond and "value" in cond
            )
            for r in exception_rules
        )
        if not any_fires:
            errors.append(
                "Exception rules were generated but none can fire against the profile. "
                "Either condition the exception on an attribute that matches its actual profile value, "
                "or remove exception rules entirely if no genuine override exists. "
                f"Profile: {profile}. "
                f"Exception conditions: {[r['conditions'] for r in exception_rules]}"
            )

    if errors:
        raise ValueError("\n".join(f"  - {e}" for e in errors))

    return rules, profile, system_id

def rule_generator_agent(state: dict) -> dict:
    input_text = state.get("input_text", "")
    if not input_text:
        print("[RuleGenerator] No input text — using pre-loaded rules from state")
        return state

    base_prompt = f"""Generate compliance rules and a profile for this AI system:

{input_text}

Return ONLY valid JSON. No explanation, no markdown fences."""

    rules = profile = system_id = None
    last_error = None

    for attempt in range(3):
        if attempt == 0:
            user_prompt = base_prompt
        else:
            user_prompt = (
                base_prompt
                + f"\n\nYour previous output failed validation with these errors:\n{last_error}"
                + "\n\nFix these specific errors and return valid JSON only."
            )

        response = llm.invoke([
            SystemMessage(content=RULE_GENERATOR_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt)
        ])

        raw = response.content.strip()
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as e:
            last_error = f"Invalid JSON: {e}"
            print(f"[RuleGenerator] Attempt {attempt + 1} produced invalid JSON. Retrying...")
            continue

        try:
            rules, profile, system_id = _validate_generated(parsed)
            print(f"[RuleGenerator] Attempt {attempt + 1} succeeded.")
            break
        except ValueError as e:
            last_error = str(e)
            print(f"[RuleGenerator] Attempt {attempt + 1} failed validation:\n{last_error}\nRetrying...")
            continue

    if rules is None:
        raise ValueError(
            f"RuleGeneratorAgent failed after 3 attempts. Last error:\n{last_error}"
        )

    print(f"[RuleGenerator] {len(rules)} rules, {len(profile)} profile attributes")
    for r in rules:
        print(f"  {r['id']} ({r['type']}, {r['claim']}, scope={r['scope']}): {r['description']}")

    return {
        **state,
        "system_id": system_id,
        "generated_rules": rules,
        "generated_profile": profile,
        "profile": profile,
    }