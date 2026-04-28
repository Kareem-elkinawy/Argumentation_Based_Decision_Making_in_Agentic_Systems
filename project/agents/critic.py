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

CRITIC_SYSTEM_PROMPT = """You are a compliance critic in a structured argumentation system.
Your role is to construct arguments AGAINST permitting a request or deployment.

You will be given:
1. A case profile as JSON
2. The Proposer's PERMIT arguments that you must challenge

Examine the profile for attributes that raise concerns, risks, or violations.
Construct one DENY argument per compliance concern, targeting a distinct dimension.
Each argument must directly challenge one of the Proposer's claims.
Only construct an argument if the profile clearly supports the concern.

Respond ONLY with a JSON array. No preamble, no explanation outside the array:
[
  {
    "claim": "DENY",
    "reasoning": "your reasoning here",
    "premises": {"attribute_name": actual_value},
    "attacks": "brief description of which Proposer argument this challenges"
  }
]"""


def _construct_deny_arguments(profile: dict, permit_arguments: list[Argument]) -> list[dict]:
    profile_text = json.dumps(
        {k: v for k, v in profile.items() if k != "system_id"},
        indent=2
    )
    proposer_args_text = "\n".join([
        f"- {arg.id}: {arg.description} (scope: {arg.scope})"
        for arg in permit_arguments
    ])
    response = llm.invoke([
        SystemMessage(content=CRITIC_SYSTEM_PROMPT),
        HumanMessage(content=f"Case profile:\n{profile_text}\n\nProposer's PERMIT arguments to challenge:\n{proposer_args_text}")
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
        print(f"[Critic] Failed to parse LLM output: {e}")
        return []


def critic_agent(state: ArgumentationState) -> dict:
    profile = state["profile"]
    permit_arguments = state["permit_arguments"]
    all_rules = state.get("generated_rules", [])

    if not permit_arguments:
        print("[Critic] No PERMIT arguments to challenge")
        return {"deny_arguments": []}

    llm_arguments = _construct_deny_arguments(profile, permit_arguments)
    print(f"[Critic] LLM constructed {len(llm_arguments)} DENY argument(s)")

    deny_arguments = []
    seen_rules = set()

    for llm_arg in llm_arguments:
        validated = validate_argument(
            claim=llm_arg.get("claim", "DENY"),
            premises=llm_arg.get("premises", {}),
            profile=profile,
            rule_type_filter=["strict", "defeasible"],
            rules=all_rules
        )
        if validated and validated.rule_id not in seen_rules:
            validated.justification = llm_arg.get("reasoning", "")
            deny_arguments.append(validated)
            seen_rules.add(validated.rule_id)
            print(f"  ✅ Validated: {validated.id} ({validated.rule_type}) — {validated.description}")
            print(f"     Attacks  : {llm_arg.get('attacks', '')}")
        else:
            print(f"  ❌ Rejected: premises={llm_arg.get('premises', {})} — no matching rule")

    return {"deny_arguments": deny_arguments}