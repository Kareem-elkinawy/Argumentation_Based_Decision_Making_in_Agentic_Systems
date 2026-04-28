import json
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from state import ArgumentationState
from argumentation.rule_engine import validate_argument
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model="llama-3.1-8b-instant", max_tokens=1000)


# ─────────────────────────────────────────────
# SYSTEM PROMPT — GENERALIZED
# ─────────────────────────────────────────────

PROPOSER_SYSTEM_PROMPT = """You are a compliance advocate in a structured argumentation system.
Your role is to construct arguments FOR permitting a request or deployment.

You will be given a case profile as JSON. Examine each attribute and determine
which ones support a positive (permit) decision.

Construct one argument per compliance dimension the profile supports.
Each argument must address a distinct dimension — do not repeat dimensions.
Only construct an argument if the profile clearly supports it.

Respond ONLY with a JSON array. No preamble, no explanation outside the array:
[
  {
    "claim": "PERMIT",
    "reasoning": "your reasoning here",
    "premises": {"attribute_name": actual_value}
  }
]"""


def _construct_permit_arguments(profile: dict) -> list[dict]:
    profile_text = json.dumps(
        {k: v for k, v in profile.items() if k != "system_id"},
        indent=2
    )
    response = llm.invoke([
        SystemMessage(content=PROPOSER_SYSTEM_PROMPT),
        HumanMessage(content=f"Case profile:\n{profile_text}")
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
        print(f"[Proposer] Failed to parse LLM output: {e}")
        return []


def proposer_agent(state: ArgumentationState) -> dict:
    profile = state["profile"]
    llm_arguments = _construct_permit_arguments(profile)
    print(f"[Proposer] LLM constructed {len(llm_arguments)} PERMIT argument(s)")

    permit_arguments = []
    seen_rules = set()
    all_rules = state.get("generated_rules", [])

    for llm_arg in llm_arguments:
        validated = validate_argument(
            claim=llm_arg.get("claim", "PERMIT"),
            premises=llm_arg.get("premises", {}),
            profile=profile,
            rule_type_filter=["strict", "defeasible"],
            rules=all_rules
        )
        if validated and validated.rule_id not in seen_rules:
            validated.justification = llm_arg.get("reasoning", "")
            permit_arguments.append(validated)
            seen_rules.add(validated.rule_id)
            print(f"  ✅ Validated: {validated.id} ({validated.rule_type}) — {validated.description}")
        else:
            print(f"  ❌ Rejected: premises={llm_arg.get('premises', {})} — no matching rule")

    return {"permit_arguments": permit_arguments}