import json
import os
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from state import ArgumentationState
from argumentation.argument import Argument
from argumentation.fact_validator import _fact_value, _fact_polarity, _values_match
from agents.json_utils import parse_json_array
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.0, max_tokens=2500)

# ─────────────────────────────────────────────────────────────────────────────
# Opposing-claims prompt — Critic A's only job is to surface BMW's (option_b's)
# acknowledged weaknesses as standalone negative claims.
# ─────────────────────────────────────────────────────────────────────────────

CRITIC_A_OPPOSING_PROMPT = """You are Critic A in a structured argumentation system.

Your only job is to generate standalone OPPOSING CLAIMS against {option_b_label} based on
{option_b_label}'s OWN acknowledged weaknesses (facts tagged polarity="opposing").

An opposing claim is an independent NEGATIVE statement about {option_b_label} grounded in one
of its own opposing facts. It is NOT an attack on a specific argument — it is a free-standing
piece of negative evidence.

For each opposing fact provided:
- Decide if it constitutes a meaningful weakness relevant to the decision criterion.
- If yes, generate one opposing claim citing that fact.
- If no, skip it.

OUTPUT FORMAT — ONLY a valid JSON array. No prose, no markdown, no comments.

Each opposing claim object:
  - "dimension":   short snake_case label for the weakness dimension
  - "support":     dict with the EXACT fact key and its EXACT value as given
  - "reasoning":   why this weakness is relevant to the decision criterion

Worked example (replace "gamma" with the ACTUAL fact key given to you):
[
  {
    "dimension": "reliability_risk",
    "support": {"gamma": false},
    "reasoning": "The fact gamma=false reveals a structural weakness in {option_b_label}
                  that directly undermines confidence in its performance on the criterion."
  }
]

If none of the facts are meaningful, return: []"""


def _format_facts_for_prompt(facts: dict) -> str:
    lines = []
    for k, entry in facts.items():
        if isinstance(entry, dict) and "value" in entry:
            value = entry["value"]
            polarity = entry.get("polarity", "supporting")
            lines.append(f'  "{k}": value={json.dumps(value)}, polarity="{polarity}"')
        else:
            lines.append(f'  "{k}": value={json.dumps(entry)}, polarity="supporting"')
    return "{\n" + ",\n".join(lines) + "\n}"


def _get_opposing_facts(facts: dict) -> dict:
    """Return all opposing-polarity facts."""
    return {k: entry for k, entry in facts.items() if _fact_polarity(entry) == "opposing"}


def _construct_opposing_claims(
    option_b_label: str,
    decision_criterion: str,
    opposing_facts: dict,
) -> list:
    prompt_text = CRITIC_A_OPPOSING_PROMPT.replace("{option_b_label}", option_b_label)
    facts_text = _format_facts_for_prompt(opposing_facts)
    available_keys = list(opposing_facts.keys())

    base_user_content = (
        f"Decision criterion: {decision_criterion}\n\n"
        f"Opposing facts of {option_b_label} (each confirmed polarity='opposing'):\n{facts_text}\n\n"
        f"Available fact keys for 'support': {available_keys}\n\n"
        f"Produce the JSON array of opposing claims."
    )

    for attempt in range(3):
        user_content = base_user_content if attempt == 0 else (
            base_user_content
            + "\n\nYour previous output failed to parse as a JSON array. "
              "Return ONLY a valid JSON array, no prose, no truncation. "
              "Keep each reasoning field on a single line."
        )
        response = llm.invoke([
            SystemMessage(content=prompt_text),
            HumanMessage(content=user_content),
        ])
        print(f"[Critic A] Attempt {attempt + 1} raw response:\n{response.content[:500]}")
        claims = parse_json_array(response.content)
        if claims or response.content.strip().startswith("[]"):
            return claims
        print(f"[Critic A] Attempt {attempt + 1}: JSON parse failed, retrying...")

    print("[Critic A] All 3 attempts failed to produce valid JSON. Returning empty.")
    return []


def _validate_opposing_claim(claim: dict, opposing_facts: dict) -> tuple:
    dimension = (claim.get("dimension") or "").strip().lower().replace(" ", "_")
    support = claim.get("support") or {}
    reasoning = (claim.get("reasoning") or "").strip()

    if not dimension:
        return False, "dimension is empty"
    if not reasoning:
        return False, "reasoning is empty"
    if not isinstance(support, dict) or not support:
        return False, "support must be a non-empty dict"

    for k, v in support.items():
        if k not in opposing_facts:
            return False, f"key '{k}' not in opposing facts"
        if not _values_match(_fact_value(opposing_facts[k]), v):
            return False, f"value mismatch for key '{k}': stored={_fact_value(opposing_facts[k])!r}, got={v!r}"
        if _fact_polarity(opposing_facts[k]) != "opposing":
            return False, f"fact '{k}' is not tagged opposing"

    return True, ""


# ─────────────────────────────────────────────────────────────────────────────
# Main agent
# ─────────────────────────────────────────────────────────────────────────────

def critic_a_agent(state: ArgumentationState) -> dict:
    if os.getenv("ABLATE") == "critic_a":
        print("[Critic A] ABLATED — returning no opposing claims.")
        return {"opposing_claims": []}

    option_b_label = state["option_b_label"]
    decision_criterion = state["decision_criterion"]
    option_b_facts = state["option_b_facts"]

    opposing_b = _get_opposing_facts(option_b_facts)
    opposing_claims = []

    if opposing_b:
        print(f"[Critic A] {len(opposing_b)} opposing fact(s) in {option_b_label}: {list(opposing_b.keys())}")
        raw_claims = _construct_opposing_claims(option_b_label, decision_criterion, opposing_b)
        print(f"[Critic A] LLM proposed {len(raw_claims)} opposing claim(s)")

        seen_dims = set()
        opp_index = 1
        for raw in raw_claims:
            if not isinstance(raw, dict):
                continue
            is_valid, err = _validate_opposing_claim(raw, opposing_b)
            if not is_valid:
                print(f"  ✗ Opposing claim rejected: {err}")
                continue

            dimension = raw["dimension"].strip().lower().replace(" ", "_")
            if dimension in seen_dims:
                print(f"  ⚠ Skipped duplicate opposing dimension '{dimension}'")
                continue

            opp_arg = Argument(
                id=f"OPP_B_{opp_index:03d}",
                claim="OPTION_B",
                dimension=dimension,
                support=raw["support"],
                reasoning=raw["reasoning"],
                argument_role="opposing",
            )
            opposing_claims.append(opp_arg)
            seen_dims.add(dimension)
            opp_index += 1
            print(f"  ✓ OPP_B_{opp_index-1:03d} | dimension={dimension} | support={raw['support']}")
    else:
        print(f"[Critic A] No opposing facts in {option_b_label}. Skipping.")

    return {"opposing_claims": opposing_claims}