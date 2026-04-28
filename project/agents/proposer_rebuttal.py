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

REBUTTAL_SYSTEM_PROMPT = """You are a compliance advocate in a structured argumentation system.
The Critic has raised objections. Your role is to rebut them using exception-based reasoning.

You will be given:
1. A case profile as JSON
2. The Critic's DENY arguments that you must rebut

Examine the profile for attributes that override, exempt, or compensate for
the Critic's concerns. Construct one exception-based PERMIT argument per rebuttal.
Only construct a rebuttal if the profile clearly supports an exception.
Do not fabricate exceptions not grounded in the profile.

Respond ONLY with a JSON array. No preamble, no explanation outside the array:
[
  {
    "claim": "PERMIT",
    "reasoning": "your rebuttal reasoning here",
    "premises": {"attribute_name": actual_value},
    "rebuts": "which Critic argument this rebuts (e.g. ARG_R6_005)"
  }
]

If no rebuttals are possible, respond with an empty array: []"""


def _construct_rebuttal_arguments(profile: dict, deny_arguments: list[Argument]) -> list[dict]:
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
        HumanMessage(content=f"Case profile:\n{profile_text}\n\nCritic's DENY arguments to rebut:\n{critic_args_text}")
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
        print(f"[Proposer Rebuttal] Failed to parse LLM output: {e}")
        return []


def proposer_rebuttal_agent(state: ArgumentationState) -> dict:
    profile = state["profile"]
    deny_arguments = state["deny_arguments"]
    all_rules = state.get("generated_rules", [])
    exception_rules = [r for r in all_rules if r["type"] == "exception"]

    if not deny_arguments:
        print("[Proposer Rebuttal] No DENY arguments to rebut")
        return {"rebuttal_arguments": []}

    target_rule_ids = [arg.rule_id for arg in deny_arguments]
    llm_arguments = _construct_rebuttal_arguments(profile, deny_arguments)
    print(f"[Proposer Rebuttal] LLM constructed {len(llm_arguments)} rebuttal(s)")

    rebuttal_arguments = []
    seen_rules = set()

    for llm_arg in llm_arguments:
        validated = validate_argument(
            claim=llm_arg.get("claim", "PERMIT"),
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
                rebuttal_arguments.append(validated)
                seen_rules.add(validated.rule_id)
                print(f"  ✅ Validated: {validated.id} ({validated.rule_type}) — {validated.description}")
                print(f"     Rebuts   : {llm_arg.get('rebuts', '')}")
            else:
                print(f"  ❌ Rejected: {validated.rule_id} does not target any active Critic argument")
        else:
            print(f"  ❌ Rejected: premises={llm_arg.get('premises', {})} — no matching exception rule")

    return {"rebuttal_arguments": rebuttal_arguments}