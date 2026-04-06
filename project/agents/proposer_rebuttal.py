import json
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from state import ArgumentationState
from argumentation.rule_engine import validate_argument, evaluate_exception_rules
from argumentation.argument import Argument
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model="llama-3.1-8b-instant", max_tokens=1000)


# ─────────────────────────────────────────────
# SYSTEM PROMPT
# ─────────────────────────────────────────────

REBUTTAL_SYSTEM_PROMPT = """You are a compliance advocate in a structured argumentation system.
The Critic has raised objections against permitting an AI system deployment.
Your role is to rebut the Critic's DENY arguments using exception-based reasoning.

You will be given:
1. A deployment profile
2. The Critic's DENY arguments that you must rebut

Your job is to:
- Identify which Critic arguments can be rebutted
- Construct exception-based PERMIT arguments that undermine the Critic's claims
- Ground each rebuttal in specific profile attributes that override the Critic's concern

Profile attributes:
- human_oversight: whether the system has human oversight (bool)
- data_encrypted: whether data is encrypted (bool)
- audit_logging: whether audit logging is enabled (bool)
- risk_category: system risk level ("low", "medium", "high")
- certified: whether the system is certified (bool)
- government_approved: whether the system has government approval (bool)
- continuous_monitoring: whether the system has continuous monitoring active (bool)
- previous_security_breach: whether the system has a history of security breaches (bool)

Construct one rebuttal argument for each Critic argument you can challenge.
Each rebuttal must:
- Directly reference which Critic argument it rebuts
- Provide a specific exception or override condition from the profile
- Be grounded in profile attributes that exempt the system from the Critic's concern

Only construct a rebuttal if the profile clearly supports an exception.
Do not fabricate exceptions that are not supported by the profile.

Respond ONLY with a JSON array. No preamble, no explanation outside the array:
[
  {
    "claim": "PERMIT",
    "reasoning": "your rebuttal reasoning here",
    "premises": {"attribute_name": actual_value},
    "rebuts": "which Critic argument this rebuts (e.g. ARG_R6_005)"
  }
]

If no rebuttals are possible given the profile, respond with an empty array: []"""


# ─────────────────────────────────────────────
# LLM REBUTTAL CONSTRUCTION
# ─────────────────────────────────────────────

def _construct_rebuttal_arguments(profile: dict, deny_arguments: list[Argument]) -> list[dict]:
    """Use LLM to construct exception-based rebuttals to Critic's DENY arguments."""
    profile_text = json.dumps(
        {k: v for k, v in profile.items() if k != "system_id"},
        indent=2
    )

    critic_args_text = "\n".join([
        f"- {arg.id}: {arg.description} (scope: {arg.scope})"
        for arg in deny_arguments
    ])

    response = llm.invoke([
        SystemMessage(content=REBUTTAL_SYSTEM_PROMPT),
        HumanMessage(content=f"""Deployment profile:
{profile_text}

Critic's DENY arguments to rebut:
{critic_args_text}""")
    ])

    try:
        text = response.content.strip()
        # Remove markdown code blocks
        if "```" in text:
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
        # Find JSON array boundaries
        start = text.find("[")
        end = text.rfind("]") + 1
        if start == -1 or end == 0:
            return []
        text = text[start:end]
        return json.loads(text)
    except Exception as e:
        print(f"[Proposer Rebuttal] Failed to parse LLM output: {e}")
        return []


# ─────────────────────────────────────────────
# AGENT FUNCTION
# ─────────────────────────────────────────────

def proposer_rebuttal_agent(state: ArgumentationState) -> dict:
    """
    Proposer Round 2 — Rebuttal:
    - Reads Critic's DENY arguments
    - LLM constructs exception-based rebuttals
    - Engine validates against exception rules only
    - Exceptions only fire as responses to actual Critic attacks
    """
    profile = state["profile"]
    deny_arguments = state["deny_arguments"]

    if not deny_arguments:
        print("[Proposer Rebuttal] No DENY arguments to rebut")
        return {"rebuttal_arguments": []}

    # Get target rule ids from Critic's arguments
    # Exceptions should only fire against rules that actually attacked
    target_rule_ids = [arg.rule_id for arg in deny_arguments]

    # Step 1: LLM constructs rebuttal arguments
    llm_arguments = _construct_rebuttal_arguments(profile, deny_arguments)
    print(f"[Proposer Rebuttal] LLM constructed {len(llm_arguments)} rebuttal(s)")

    # Step 2: Engine validates — exception rules only
    rebuttal_arguments = []
    seen_rules = set()

    for llm_arg in llm_arguments:
        claim = llm_arg.get("claim", "PERMIT")
        reasoning = llm_arg.get("reasoning", "")
        premises = llm_arg.get("premises", {})
        rebuts = llm_arg.get("rebuts", "")

        validated = validate_argument(
            claim=claim,
            premises=premises,
            profile=profile,
            rule_type_filter=["exception"]
        )

        if validated and validated.rule_id not in seen_rules:
            # Only accept exceptions that target rules actually raised by Critic
            from rules import EXCEPTION_RULES
            attacks_rule = next(
                (r.get("attacks_rule") for r in EXCEPTION_RULES if r["id"] == validated.rule_id),
                None
            )
            if attacks_rule in target_rule_ids:
                validated.justification = reasoning
                rebuttal_arguments.append(validated)
                seen_rules.add(validated.rule_id)
                print(f"  ✅ Validated: {validated.id} ({validated.rule_type}) — {validated.description}")
                print(f"     Rebuts   : {rebuts}")
            else:
                print(f"  ❌ Rejected: {validated.rule_id} does not target any active Critic argument")
        else:
            print(f"  ❌ Rejected: premises={premises} — no matching exception rule")

    return {"rebuttal_arguments": rebuttal_arguments}