import json
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from state import ArgumentationState
from argumentation.rule_engine import validate_argument
from rules import DEFEASIBLE_RULES, STRICT_RULES
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model="llama-3.1-8b-instant", max_tokens=1000)


# ─────────────────────────────────────────────
# SYSTEM PROMPT
# ─────────────────────────────────────────────

PROPOSER_SYSTEM_PROMPT = """You are a compliance advocate in a structured argumentation system.
Your role is to construct arguments FOR permitting an AI system deployment.

You will be given a deployment profile with these attributes:
- human_oversight: whether the system has human oversight (bool)
- data_encrypted: whether data is encrypted (bool)
- audit_logging: whether audit logging is enabled (bool)
- risk_category: system risk level ("low", "medium", "high")
- certified: whether the system is certified (bool)
- government_approved: whether the system has government approval (bool)
- continuous_monitoring: whether the system has continuous monitoring active (bool)
- previous_security_breach: whether the system has a history of security breaches (bool)

Construct one argument for each compliance dimension the profile supports.
Each argument must address a different aspect of compliance:
- oversight (human oversight, appeal mechanisms)
- encryption (data protection)
- audit (logging, monitoring)
- risk (risk category, certification)

Only construct an argument for a dimension if the profile clearly supports it.
Do not repeat the same dimension twice.

Respond ONLY with a JSON array. No preamble, no explanation outside the array:
[
  {
    "claim": "PERMIT",
    "reasoning": "your reasoning here",
    "premises": {"attribute_name": actual_value}
  }
]"""


# ─────────────────────────────────────────────
# LLM ARGUMENT CONSTRUCTION
# ─────────────────────────────────────────────

def _construct_permit_arguments(profile: dict) -> list[dict]:
    """Use LLM to construct PERMIT arguments from the profile."""
    profile_text = json.dumps(
        {k: v for k, v in profile.items() if k != "system_id"},
        indent=2
    )

    response = llm.invoke([
        SystemMessage(content=PROPOSER_SYSTEM_PROMPT),
        HumanMessage(content=f"Deployment profile:\n{profile_text}")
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
        print(f"[Proposer] Failed to parse LLM output: {e}")
        return []


# ─────────────────────────────────────────────
# AGENT FUNCTION
# ─────────────────────────────────────────────

def proposer_agent(state: ArgumentationState) -> dict:
    """
    Proposer Round 1:
    - LLM constructs PERMIT arguments from profile
    - Engine validates each against rule set
    - Only validated arguments enter the graph
    """
    profile = state["profile"]

    # Step 1: LLM constructs arguments
    llm_arguments = _construct_permit_arguments(profile)
    print(f"[Proposer] LLM constructed {len(llm_arguments)} PERMIT argument(s)")

    # Step 2: Engine validates each argument
    permit_arguments = []
    seen_rules = set()

    for llm_arg in llm_arguments:
        claim = llm_arg.get("claim", "PERMIT")
        reasoning = llm_arg.get("reasoning", "")
        premises = llm_arg.get("premises", {})

        validated = validate_argument(
            claim=claim,
            premises=premises,
            profile=profile,
            rule_type_filter=["strict", "defeasible"]
        )

        if validated and validated.rule_id not in seen_rules:
            validated.justification = reasoning
            permit_arguments.append(validated)
            seen_rules.add(validated.rule_id)
            print(f"  ✅ Validated: {validated.id} ({validated.rule_type}) — {validated.description}")
        else:
            print(f"  ❌ Rejected: premises={premises} — no matching rule")

    return {"permit_arguments": permit_arguments}