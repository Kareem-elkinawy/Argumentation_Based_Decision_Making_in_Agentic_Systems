import json
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from state import ArgumentationState
from argumentation.argument import Argument, Attack
from argumentation.fact_validator import _fact_value, _fact_polarity, _values_match
from agents.json_utils import parse_json_array
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.3, max_tokens=1800)

# ─────────────────────────────────────────────────────────────────────────────
# Phase 1 — Attack prompt (unchanged from before)
# ─────────────────────────────────────────────────────────────────────────────

CRITIC_A_ATTACK_PROMPT = """You are Critic A in a structured argumentation system.
Your role is to attack the arguments made FOR {option_b_label} (the OPPOSING side).

You are given:
1. The decision criterion (what matters most)
2. The original input text (the full problem statement provided by the user)
3. The opposing side's arguments (each with id, dimension, support, reasoning)
4. Your own side's facts: facts about {option_a_label}, each tagged with polarity:
   - "supporting": a strength of {option_a_label}
   - "opposing":   a weakness of {option_a_label}

Your task — for each opposing argument, decide whether to attack it. You may attack zero,
some, or all of them.

There are THREE attack types:

  1. "rebuttal" — Contest the CONCLUSION of the target argument on the SAME dimension.
     The fact you cite in counter_support MUST share at least one key with the target's
     `support` dict — meaning you are contesting the same attribute the target relied on.
     Example: target supports its claim with {"interior_quality": "best"}; your rebuttal
     cites {"interior_quality": "good"}. MUST cite at least one fact in counter_support.

  2. "undermining" — Contest a PREMISE of the target argument. Cite a fact from your own side
     showing the target's reasoning is misleading or incomplete. The cited fact may be on
     a different attribute, but it must clearly bear on the target's reasoning.
     MUST cite at least one fact in counter_support.

  3. "input_concern" — Identify a concern in the ORIGINAL INPUT TEXT the target ignored.
     MUST quote a SHORT phrase (5-25 words) verbatim from the input in input_quote.
     counter_support must be empty for this type.

RULES:
- Only attack if you have concrete grounds AND your counter-fact is genuinely relevant
  to the target argument's claim. Do NOT attack with a fact on an unrelated dimension.
- Do NOT invent facts. Do NOT cite facts about {option_b_label}.
- counter_support keys MUST come from your own facts dictionary.
- counter_support values must match the underlying value of your fact.
- For rebuttal: at least one counter_support key MUST match a key in the target's support.
- For input_concern: input_quote MUST be verbatim in the input text.

OUTPUT FORMAT — ONLY a valid JSON array. No prose, no markdown, no comments.

Each attack object:
  - "target_argument_id": must match one of the valid opposing argument ids
  - "attack_type":        "rebuttal" | "undermining" | "input_concern"
  - "counter_support":    dict of own fact keys→values; empty {} for input_concern
  - "input_quote":        verbatim input substring for input_concern; null otherwise
  - "reasoning":          why the target argument fails

Worked example (replace "alpha"/"beta" with ACTUAL fact keys, replace ids with ACTUAL ids):
[
  {
    "target_argument_id": "ARG_B_001",
    "attack_type": "rebuttal",
    "counter_support": {"alpha": true},
    "input_quote": null,
    "reasoning": "Our fact alpha=true directly overrides this claim..."
  }
]

If you have no valid attacks, return: []"""


# ─────────────────────────────────────────────────────────────────────────────
# Phase 2 — Opposing claims prompt
# ─────────────────────────────────────────────────────────────────────────────

CRITIC_A_OPPOSING_PROMPT = """You are Critic A in a structured argumentation system.

In Phase 1 you attacked {option_b_label}'s arguments. Some of {option_b_label}'s known
weaknesses (opposing facts) were NOT used in those attacks. Your task now is to generate
standalone opposing claims from these unused weaknesses.

An opposing claim is NOT an attack on a specific argument. It is an independent negative
statement about {option_b_label} grounded in one of its own acknowledged weaknesses.

For each unused opposing fact provided:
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

If none of the unused facts are meaningful, return: []"""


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


def _get_used_fact_keys(attacks: list) -> set:
    """Collect all fact keys cited in accepted attacks' counter_support."""
    used = set()
    for atk in attacks:
        used.update(atk.counter_support.keys())
    return used


def _get_unused_opposing_facts(facts: dict, used_keys: set) -> dict:
    """Return opposing-polarity facts whose keys were not used in any attack."""
    unused = {}
    for k, entry in facts.items():
        if k in used_keys:
            continue
        if _fact_polarity(entry) == "opposing":
            unused[k] = entry
    return unused


# ─────────────────────────────────────────────────────────────────────────────
# Phase 1 helpers
# ─────────────────────────────────────────────────────────────────────────────

def _construct_attacks(
    option_a_label: str,
    option_b_label: str,
    decision_criterion: str,
    option_a_facts: dict,
    option_b_arguments: list,
    input_text: str,
) -> list:
    prompt_text = (
        CRITIC_A_ATTACK_PROMPT
        .replace("{option_a_label}", option_a_label)
        .replace("{option_b_label}", option_b_label)
    )

    target_args_text = "\n".join(
        f"  - id={a.id} | dimension={a.dimension} | support={a.support} | reasoning={a.reasoning}"
        for a in option_b_arguments
    )
    facts_text = _format_facts_for_prompt(option_a_facts)
    valid_target_ids = [a.id for a in option_b_arguments]
    available_keys = list(option_a_facts.keys())

    user_content = (
        f"Decision criterion: {decision_criterion}\n\n"
        f"Original input text:\n\"\"\"\n{input_text}\n\"\"\"\n\n"
        f"Opposing arguments (FOR {option_b_label}) you may attack:\n{target_args_text}\n\n"
        f"Valid target_argument_id values: {valid_target_ids}\n\n"
        f"Your own side's facts (about {option_a_label}, each with polarity):\n{facts_text}\n\n"
        f"Available keys for counter_support: {available_keys}\n\n"
        f"Produce the JSON array of attacks."
    )

    response = llm.invoke([
        SystemMessage(content=prompt_text),
        HumanMessage(content=user_content),
    ])
    print(f"[Critic A] Raw LLM attack response:\n{response.content[:600]}")
    return parse_json_array(response.content)


def _validate_attack(attack: dict, target_args_by_id: dict, option_a_facts: dict, input_text: str) -> tuple:
    target_id = (attack.get("target_argument_id") or "").strip()
    attack_type = (attack.get("attack_type") or "").strip().lower()
    counter_support = attack.get("counter_support") or {}
    input_quote = (attack.get("input_quote") or "").strip()
    reasoning = (attack.get("reasoning") or "").strip()

    if target_id not in target_args_by_id:
        return False, f"target_argument_id '{target_id}' not in valid ids"
    if attack_type not in ("rebuttal", "undermining", "input_concern"):
        return False, f"invalid attack_type '{attack_type}'"
    if not reasoning:
        return False, "reasoning is empty"

    if attack_type in ("rebuttal", "undermining"):
        if not isinstance(counter_support, dict) or not counter_support:
            return False, f"{attack_type} must have non-empty counter_support"
        for k, v in counter_support.items():
            if k not in option_a_facts:
                return False, f"key '{k}' not in option_a_facts"
            if not _values_match(_fact_value(option_a_facts[k]), v):
                return False, f"value mismatch for key '{k}': stored={_fact_value(option_a_facts[k])!r}, got={v!r}"

        # B1: rebuttal must contest at least one key from target's support
        if attack_type == "rebuttal":
            target_support_keys = set(target_args_by_id[target_id].support.keys())
            counter_keys = set(counter_support.keys())
            if not (target_support_keys & counter_keys):
                return False, (
                    f"rebuttal must share at least one key with target's support "
                    f"{sorted(target_support_keys)}; got counter_support keys {sorted(counter_keys)}"
                )
    else:
        if not input_quote:
            return False, "input_concern requires input_quote"
        if input_quote not in input_text:
            return False, f"input_quote not verbatim in input_text: '{input_quote[:50]}...'"
        if len(input_quote.split()) < 3:
            return False, "input_quote too short (< 3 words)"

    return True, ""


# ─────────────────────────────────────────────────────────────────────────────
# Phase 2 helpers
# ─────────────────────────────────────────────────────────────────────────────

def _construct_opposing_claims(
    option_b_label: str,
    decision_criterion: str,
    unused_opposing_facts: dict,
) -> list:
    prompt_text = (
        CRITIC_A_OPPOSING_PROMPT
        .replace("{option_b_label}", option_b_label)
    )

    facts_text = _format_facts_for_prompt(unused_opposing_facts)
    available_keys = list(unused_opposing_facts.keys())

    user_content = (
        f"Decision criterion: {decision_criterion}\n\n"
        f"Unused opposing facts of {option_b_label} (each confirmed polarity='opposing'):\n{facts_text}\n\n"
        f"Available fact keys for 'support': {available_keys}\n\n"
        f"Produce the JSON array of opposing claims."
    )

    response = llm.invoke([
        SystemMessage(content=prompt_text),
        HumanMessage(content=user_content),
    ])
    return parse_json_array(response.content)


def _validate_opposing_claim(claim: dict, unused_opposing_facts: dict) -> tuple:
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
        if k not in unused_opposing_facts:
            return False, f"key '{k}' not in unused opposing facts"
        if not _values_match(_fact_value(unused_opposing_facts[k]), v):
            return False, f"value mismatch for key '{k}': stored={_fact_value(unused_opposing_facts[k])!r}, got={v!r}"
        if _fact_polarity(unused_opposing_facts[k]) != "opposing":
            return False, f"fact '{k}' is not tagged opposing"

    return True, ""


# ─────────────────────────────────────────────────────────────────────────────
# Main agent
# ─────────────────────────────────────────────────────────────────────────────

def critic_a_agent(state: ArgumentationState) -> dict:
    option_a_label = state["option_a_label"]
    option_b_label = state["option_b_label"]
    decision_criterion = state["decision_criterion"]
    option_a_facts = state["option_a_facts"]
    option_b_facts = state["option_b_facts"]
    option_b_arguments = state.get("option_b_arguments", [])
    input_text = state.get("input_text", "")

    # ── Phase 1: Attacks ─────────────────────────────────────────────────────
    print(f"[Critic A] Phase 1 — examining {len(option_b_arguments)} argument(s) from {option_b_label}")

    attacks = []
    if option_b_arguments:
        raw_attacks = _construct_attacks(
            option_a_label, option_b_label, decision_criterion,
            option_a_facts, option_b_arguments, input_text,
        )
        print(f"[Critic A] LLM proposed {len(raw_attacks)} attack(s)")

        target_args_by_id = {a.id: a for a in option_b_arguments}
        atk_index = 1
        for raw in raw_attacks:
            if not isinstance(raw, dict):
                continue
            is_valid, err = _validate_attack(raw, target_args_by_id, option_a_facts, input_text)
            if not is_valid:
                print(f"  ✗ Attack rejected: {err}")
                continue

            attack_type = raw["attack_type"].lower()
            atk = Attack(
                id=f"ATK_A_{atk_index:03d}",
                attacker="CRITIC_A",
                target_argument_id=raw["target_argument_id"],
                attack_type=attack_type,
                counter_support=raw.get("counter_support") or {},
                reasoning=raw["reasoning"],
                input_quote=raw.get("input_quote") if attack_type == "input_concern" else None,
            )
            attacks.append(atk)
            atk_index += 1

            if attack_type == "input_concern":
                print(f"  ✓ ATK_A_{atk_index-1:03d} | {attack_type} | target={atk.target_argument_id} | quote=\"{atk.input_quote[:60]}...\"")
            else:
                print(f"  ✓ ATK_A_{atk_index-1:03d} | {attack_type} | target={atk.target_argument_id} | counter={atk.counter_support}")
    else:
        print("[Critic A] No opposing arguments — skipping Phase 1.")

    # ── Phase 2: Opposing claims from unused opposing facts ───────────────────
    used_keys = _get_used_fact_keys(attacks)
    unused_opposing = _get_unused_opposing_facts(option_b_facts, used_keys)

    opposing_claims = []
    if unused_opposing:
        print(f"[Critic A] Phase 2 — {len(unused_opposing)} unused opposing fact(s) in {option_b_label}: {list(unused_opposing.keys())}")
        raw_claims = _construct_opposing_claims(option_b_label, decision_criterion, unused_opposing)
        print(f"[Critic A] LLM proposed {len(raw_claims)} opposing claim(s)")

        seen_dims = set()
        opp_index = 1
        for raw in raw_claims:
            if not isinstance(raw, dict):
                continue
            is_valid, err = _validate_opposing_claim(raw, unused_opposing)
            if not is_valid:
                print(f"  ✗ Opposing claim rejected: {err}")
                continue

            dimension = raw["dimension"].strip().lower().replace(" ", "_")
            if dimension in seen_dims:
                print(f"  ⚠ Skipped duplicate opposing dimension '{dimension}'")
                continue

            # claim="OPTION_B" means this is negative evidence AGAINST Option B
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
        print(f"[Critic A] Phase 2 — no unused opposing facts in {option_b_label}. Skipping.")

    return {
        "critic_a_attacks": attacks,
        "opposing_claims": opposing_claims,
    }
