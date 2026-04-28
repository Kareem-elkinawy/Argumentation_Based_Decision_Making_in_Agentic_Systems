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
# SYSTEM PROMPT — GENERALIZED
# ─────────────────────────────────────────────

COUNTER_REBUTTAL_SYSTEM_PROMPT = """You are a compliance critic in a structured argumentation system.
The Proposer has active PERMIT arguments in this case. Your role is to raise exception-based
DENY arguments that directly challenge those PERMIT claims, using attributes in the profile
that override or invalidate those permissions.

You will be given:
1. A case profile as JSON
2. The Proposer's PERMIT arguments that you must challenge

Examine the profile for attributes that invalidate or override the Proposer's PERMIT claims.
Construct one exception-based DENY argument per PERMIT claim you can challenge.
Only construct an argument if the profile clearly supports it.
Do not fabricate arguments not grounded in the profile.

Respond ONLY with a JSON array. No preamble, no explanation outside the array:
[
  {
    "claim": "DENY",
    "reasoning": "your reasoning here",
    "premises": {"attribute_name": actual_value},
    "counter_rebuts": "which PERMIT argument this challenges (e.g. ARG_R4_002)"
  }
]

If no exception-based DENY arguments are possible, respond with an empty array: []"""

def _construct_counter_rebuttal_arguments(profile: dict, permit_arguments: list[Argument]) -> list[dict]:
    profile_text = json.dumps(
        {k: v for k, v in profile.items() if k != "system_id"},
        indent=2
    )
    permit_args_text = "\n".join([
        f"- {arg.id}: {arg.description} (scope: {arg.scope})"
        for arg in permit_arguments
    ])
    response = llm.invoke([
        SystemMessage(content=COUNTER_REBUTTAL_SYSTEM_PROMPT),
        HumanMessage(content=f"Case profile:\n{profile_text}\n\nProposer's PERMIT arguments to challenge:\n{permit_args_text}")
    ])
    try:
        text = response.content.strip()
        if "```" in text:
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
        start = text.find("[")
        end = text.rfind("]") + 1
        if start == -1 or end == 0:
            return []
        return json.loads(text[start:end])
    except Exception as e:
        print(f"[Critic Rebuttal] Failed to parse LLM output: {e}")
        return []


def critic_rebuttal_agent(state: ArgumentationState) -> dict:
    profile = state["profile"]
    permit_arguments = state["permit_arguments"]
    all_rules = state.get("generated_rules", [])
    exception_rules = [r for r in all_rules if r["type"] == "exception"]

    if not permit_arguments:
        print("[Critic Rebuttal] No PERMIT arguments to challenge")
        return {"counter_rebuttal_arguments": []}

    target_rule_ids = [arg.rule_id for arg in permit_arguments]

    llm_arguments = _construct_counter_rebuttal_arguments(profile, permit_arguments)
    print(f"[Critic Rebuttal] LLM constructed {len(llm_arguments)} counter-rebuttal(s)")

    counter_rebuttal_arguments = []
    seen_rules = set()

    for llm_arg in llm_arguments:
        validated = validate_argument(
            claim=llm_arg.get("claim", "DENY"),
            premises=llm_arg.get("premises", {}),
            profile=profile,
            rule_type_filter=["exception"],
            rules=all_rules          # ← pass rules here
        )
        if validated and validated.rule_id not in seen_rules:
            attacks_rule = next(
                (r.get("attacks_rule") for r in exception_rules if r["id"] == validated.rule_id),
                None
            )
            if attacks_rule in target_rule_ids:
                validated.justification = llm_arg.get("reasoning", "")
                counter_rebuttal_arguments.append(validated)
                seen_rules.add(validated.rule_id)
                print(f"  ✅ Validated: {validated.id} ({validated.rule_type}) — {validated.description}")
                print(f"     Counter-rebuts: {llm_arg.get('counter_rebuts', '')}")
            else:
                print(f"  ❌ Rejected: {validated.rule_id} does not target any active rebuttal argument")
        else:
            print(f"  ❌ Rejected: premises={llm_arg.get('premises', {})} — no matching exception rule")

    return {"counter_rebuttal_arguments": counter_rebuttal_arguments}