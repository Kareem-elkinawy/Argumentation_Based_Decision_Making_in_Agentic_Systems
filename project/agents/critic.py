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

CRITIC_SYSTEM_PROMPT = """You are a compliance critic in a structured argumentation system.
Your role is to construct arguments AGAINST permitting an AI system deployment.

You will be given:
1. A deployment profile
2. The Proposer's PERMIT arguments that you must challenge

Your job is to:
- Identify weaknesses in the Proposer's arguments
- Construct DENY arguments that directly challenge the Proposer's claims
- Ground each argument in specific profile attributes that raise compliance concerns

Profile attributes:
- human_oversight: whether the system has human oversight (bool)
- data_encrypted: whether data is encrypted (bool)
- audit_logging: whether audit logging is enabled (bool)
- risk_category: system risk level ("low", "medium", "high")
- certified: whether the system is certified (bool)
- government_approved: whether the system has government approval (bool)
- continuous_monitoring: whether the system has continuous monitoring active (bool)
- previous_security_breach: whether the system has a history of security breaches (bool)

Construct one DENY argument for each compliance concern you identify.
Each argument must address a different compliance dimension:
- oversight (human oversight, accountability)
- encryption (data protection)
- audit (logging, monitoring)
- risk (risk category, certification status)

Only construct an argument if the profile clearly supports the concern.
Do not repeat the same dimension twice.

Respond ONLY with a JSON array. No preamble, no explanation outside the array:
[
  {
    "claim": "DENY",
    "reasoning": "your reasoning here",
    "premises": {"attribute_name": actual_value},
    "attacks": "brief description of which Proposer argument this challenges"
  }
]"""


# ─────────────────────────────────────────────
# LLM ARGUMENT CONSTRUCTION
# ─────────────────────────────────────────────

def _construct_deny_arguments(profile: dict, permit_arguments: list[Argument]) -> list[dict]:
    """Use LLM to construct DENY arguments targeting Proposer's arguments."""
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
        HumanMessage(content=f"""Deployment profile:
{profile_text}

Proposer's PERMIT arguments to challenge:
{proposer_args_text}""")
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
        print(f"[Critic] Failed to parse LLM output: {e}")
        return []


# ─────────────────────────────────────────────
# AGENT FUNCTION
# ─────────────────────────────────────────────

def critic_agent(state: ArgumentationState) -> dict:
    """
    Critic Round 1:
    - Reads Proposer's specific arguments
    - LLM constructs DENY arguments targeting Proposer's claims
    - Engine validates each against rule set
    - Only validated arguments enter the graph
    """
    profile = state["profile"]
    permit_arguments = state["permit_arguments"]

    if not permit_arguments:
        print("[Critic] No PERMIT arguments to challenge")
        return {"deny_arguments": []}

    # Step 1: LLM constructs counter-arguments
    llm_arguments = _construct_deny_arguments(profile, permit_arguments)
    print(f"[Critic] LLM constructed {len(llm_arguments)} DENY argument(s)")

    # Step 2: Engine validates each argument
    deny_arguments = []
    seen_rules = set()

    for llm_arg in llm_arguments:
        claim = llm_arg.get("claim", "DENY")
        reasoning = llm_arg.get("reasoning", "")
        premises = llm_arg.get("premises", {})
        attacks = llm_arg.get("attacks", "")

        validated = validate_argument(
            claim=claim,
            premises=premises,
            profile=profile,
            rule_type_filter=["strict", "defeasible"]
        )

        if validated and validated.rule_id not in seen_rules:
            validated.justification = reasoning
            deny_arguments.append(validated)
            seen_rules.add(validated.rule_id)
            print(f"  ✅ Validated: {validated.id} ({validated.rule_type}) — {validated.description}")
            print(f"     Attacks  : {attacks}")
        else:
            print(f"  ❌ Rejected: premises={premises} — no matching rule")

    return {"deny_arguments": deny_arguments}