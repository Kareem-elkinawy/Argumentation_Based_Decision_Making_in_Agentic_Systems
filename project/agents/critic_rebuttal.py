import json
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from state import ArgumentationState
from argumentation.rule_engine import validate_argument
from argumentation.argument import Argument
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model="llama-3.1-8b-instant", max_tokens=1000)


# ─────────────────────────────────────────────
# SYSTEM PROMPT
# ─────────────────────────────────────────────

COUNTER_REBUTTAL_SYSTEM_PROMPT = """You are a compliance critic in a structured argumentation system.
The Proposer has attempted to rebut your objections using exception-based arguments.
Your role is to counter-rebut the Proposer's rebuttal arguments.

You will be given:
1. A deployment profile
2. The Proposer's rebuttal arguments that you must challenge

Your job is to:
- Identify which rebuttal arguments can be undermined
- Construct exception-based DENY arguments that invalidate the Proposer's rebuttals
- Ground each counter-rebuttal in specific profile attributes that override the Proposer's exception

Profile attributes:
- human_oversight: whether the system has human oversight (bool)
- data_encrypted: whether data is encrypted (bool)
- audit_logging: whether audit logging is enabled (bool)
- risk_category: system risk level ("low", "medium", "high")
- certified: whether the system is certified (bool)
- government_approved: whether the system has government approval (bool)
- continuous_monitoring: whether the system has continuous monitoring active (bool)
- previous_security_breach: whether the system has a history of security breaches (bool)

Construct one counter-rebuttal for each Proposer rebuttal you can challenge.
Each counter-rebuttal must:
- Directly reference which rebuttal argument it counter-rebuts
- Provide a specific exception condition from the profile that invalidates the Proposer's exception
- Be grounded in profile attributes that override the Proposer's rebuttal

Only construct a counter-rebuttal if the profile clearly supports it.
Do not fabricate counter-rebuttals that are not supported by the profile.

Respond ONLY with a JSON array. No preamble, no explanation outside the array:
[
  {
    "claim": "DENY",
    "reasoning": "your counter-rebuttal reasoning here",
    "premises": {"attribute_name": actual_value},
    "counter_rebuts": "which rebuttal argument this counter-rebuts (e.g. ARG_R9_008)"
  }
]

If no counter-rebuttals are possible given the profile, respond with an empty array: []"""


# ─────────────────────────────────────────────
# LLM COUNTER-REBUTTAL CONSTRUCTION
# ─────────────────────────────────────────────

def _construct_counter_rebuttal_arguments(
    profile: dict,
    rebuttal_arguments: list[Argument]
) -> list[dict]:
    """Use LLM to construct DENY exception arguments against Proposer's rebuttals."""
    profile_text = json.dumps(
        {k: v for k, v in profile.items() if k != "system_id"},
        indent=2
    )

    rebuttal_args_text = "\n".join([
        f"- {arg.id}: {arg.description} (scope: {arg.scope})"
        for arg in rebuttal_arguments
    ])

    response = llm.invoke([
        SystemMessage(content=COUNTER_REBUTTAL_SYSTEM_PROMPT),
        HumanMessage(content=f"""Deployment profile:
{profile_text}

Proposer's rebuttal arguments to counter:
{rebuttal_args_text}""")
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
        print(f"[Critic Rebuttal] Failed to parse LLM output: {e}")
        return []


# ─────────────────────────────────────────────
# AGENT FUNCTION
# ─────────────────────────────────────────────

def critic_rebuttal_agent(state: ArgumentationState) -> dict:
    """
    Critic Round 2 — Counter-Rebuttal:
    - Reads Proposer's rebuttal arguments
    - LLM constructs DENY exception arguments against rebuttals
    - Engine validates against exception rules only
    - Only fires exceptions that target rules actually raised by Proposer
    """
    profile = state["profile"]
    rebuttal_arguments = state["rebuttal_arguments"]

    if not rebuttal_arguments:
        print("[Critic Rebuttal] No rebuttal arguments to counter")
        return {"counter_rebuttal_arguments": []}

    # Target rule ids from ALL Proposer arguments (Round 1 + Round 2)
    permit_arguments = state["permit_arguments"]
    target_rule_ids = [arg.rule_id for arg in permit_arguments + rebuttal_arguments]

    # Step 1: LLM constructs counter-rebuttal arguments
    llm_arguments = _construct_counter_rebuttal_arguments(profile, rebuttal_arguments)
    print(f"[Critic Rebuttal] LLM constructed {len(llm_arguments)} counter-rebuttal(s)")

    # Step 2: Engine validates — exception rules only
    counter_rebuttal_arguments = []
    seen_rules = set()

    for llm_arg in llm_arguments:
        claim = llm_arg.get("claim", "DENY")
        reasoning = llm_arg.get("reasoning", "")
        premises = llm_arg.get("premises", {})
        counter_rebuts = llm_arg.get("counter_rebuts", "")

        validated = validate_argument(
            claim=claim,
            premises=premises,
            profile=profile,
            rule_type_filter=["exception"]
        )

        if validated and validated.rule_id not in seen_rules:
            # Only accept exceptions that target rules actually raised by Proposer
            from rules import EXCEPTION_RULES
            attacks_rule = next(
                (r.get("attacks_rule") for r in EXCEPTION_RULES if r["id"] == validated.rule_id),
                None
            )

            if attacks_rule in target_rule_ids:
                validated.justification = reasoning
                counter_rebuttal_arguments.append(validated)
                seen_rules.add(validated.rule_id)
                print(f"  ✅ Validated: {validated.id} ({validated.rule_type}) — {validated.description}")
                print(f"     Counter-rebuts: {counter_rebuts}")
            else:
                print(f"  ❌ Rejected: {validated.rule_id} does not target any active rebuttal argument")
        else:
            print(f"  ❌ Rejected: premises={premises} — no matching exception rule")

    return {"counter_rebuttal_arguments": counter_rebuttal_arguments}