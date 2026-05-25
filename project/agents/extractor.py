import json
import os
import re
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.1, max_tokens=2000)

EXTRACTOR_SYSTEM_PROMPT = """You are an information extractor for a decision argumentation system.

Given a free-text description of a decision problem, extract:

STEP 1 — Identify the two options being decided between.
STEP 2 — Identify the decision criterion: what matters most, or the primary concern.
STEP 3 — Extract facts ABOUT Option A: every attribute mentioned in the input that
         describes Option A — INCLUDING strengths AND weaknesses. The goal is a complete
         factual description of Option A, not advocacy for it.
STEP 4 — Extract facts ABOUT Option B: same rule, applied to Option B.

For EACH fact you extract, you must also tag its POLARITY relative to the option it describes:

  - "supporting": the fact is a strength of this option with respect to the decision criterion
  - "opposing":   the fact is a weakness of this option with respect to the decision criterion

CROSS-OPTION COMPARISON RULE (REQUIRED):
When both options have a fact on the SAME dimension, determine polarity by comparing the
two values against the decision criterion:

  - The side whose value performs BETTER on the criterion is "supporting" on that dimension
  - The side whose value performs WORSE on the criterion is "opposing" on that dimension
  - Two facts on the same dimension on opposite sides CANNOT both be "supporting" — one must
    be a strength and the other a weakness, unless the values are genuinely equal

The DIRECTION of "better" depends on the dimension being compared and must be inferred
from the criterion. For each shared dimension, decide whether moving the value up or
moving the value down brings an option closer to satisfying the criterion, then label
accordingly. Do not assume a fixed direction across dimensions — always infer it from
how the criterion is phrased.

For facts that exist on only ONE side (no comparable fact on the other option), judge
polarity by whether the fact moves that option closer to (supporting) or further from
(opposing) satisfying the criterion.

You MUST commit to either "supporting" or "opposing" for every extracted fact. Do not
default. If a fact is so genuinely ambiguous that neither rule above resolves it, OMIT
the fact entirely rather than guess a polarity.

IMPORTANT: Include weaknesses. Every weakness mentioned in the input must be tagged
"opposing" and INCLUDED — do not cherry-pick only favorable facts for an option.

Each fact set must:
- Contain attributes relevant to the option (strengths AND weaknesses)
- Use snake_case keys
- Use only bool, str, int, or float values for "value" — no nested objects or arrays
- Have at least 2 attributes each
- NOT invent facts not stated or clearly implied in the text
- NEVER use null, None, or empty strings as a value. If a fact is mentioned but you cannot
  determine a concrete value, OMIT it entirely — do not include the attribute at all.

The same attribute key CAN appear in both fact sets, typically with opposite polarities
when the two options have comparable values on that dimension.

OUTPUT — ONLY this JSON, no markdown, no explanation:
{
  "case_id": "CASE_001",
  "option_a_label": "...",
  "option_b_label": "...",
  "decision_criterion": "...",
  "option_a_facts": {
    "attribute_name": {"value": <bool|str|int|float>, "polarity": "supporting" | "opposing"}
  },
  "option_b_facts": {
    "attribute_name": {"value": <bool|str|int|float>, "polarity": "supporting" | "opposing"}
  }
}

RULES:
- option_a_label and option_b_label must be concise noun phrases
- decision_criterion must be a short phrase stating what matters most
- boolean values: true or false (JSON booleans, not strings)
- string values: short descriptive strings
- numeric values: plain numbers
- polarity: must be exactly "supporting" or "opposing" """


def _validate_extracted(parsed: dict) -> tuple:
    """Validates and normalizes the extracted JSON.
    Returns (case_id, option_a, option_b, criterion, option_a_facts, option_b_facts)
    where each fact is {"value": ..., "polarity": ...}.
    """
    errors = []

    option_a = parsed.get("option_a_label", "").strip()
    option_b = parsed.get("option_b_label", "").strip()
    criterion = parsed.get("decision_criterion", "").strip()
    raw_a = parsed.get("option_a_facts", {})
    raw_b = parsed.get("option_b_facts", {})
    case_id = parsed.get("case_id", "CASE_001")

    if not option_a:
        errors.append("option_a_label is missing or empty")
    if not option_b:
        errors.append("option_b_label is missing or empty")
    if not criterion:
        errors.append("decision_criterion is missing or empty")
    # Note: minimum-count check on facts is done AFTER filtering (see end of function)

    def _check_facts(facts: dict, side: str) -> dict:
        """Skip malformed facts with a warning. Returns only valid {value, polarity} entries."""
        normalized = {}
        for k, entry in facts.items():
            if not isinstance(entry, dict):
                print(f"  ⚠ [Extractor] Skipped {side}['{k}']: must be a dict, got {type(entry).__name__}")
                continue
            if "value" not in entry:
                print(f"  ⚠ [Extractor] Skipped {side}['{k}']: missing 'value' field")
                continue
            if "polarity" not in entry:
                print(f"  ⚠ [Extractor] Skipped {side}['{k}']: missing 'polarity' field")
                continue

            value = entry["value"]
            polarity = entry["polarity"]

            # Reject null / None / empty string values
            if value is None:
                print(f"  ⚠ [Extractor] Skipped {side}['{k}']: null/None value not allowed")
                continue
            if isinstance(value, str) and value.strip() == "":
                print(f"  ⚠ [Extractor] Skipped {side}['{k}']: empty string value not allowed")
                continue
            if not isinstance(value, (bool, str, int, float)):
                print(f"  ⚠ [Extractor] Skipped {side}['{k}']: invalid value type {type(value).__name__}")
                continue
            if polarity not in ("supporting", "opposing"):
                print(f"  ⚠ [Extractor] Skipped {side}['{k}']: polarity must be 'supporting' or 'opposing', got '{polarity}'")
                continue

            normalized[k] = {"value": value, "polarity": polarity}
        return normalized

    option_a_facts = _check_facts(raw_a, "option_a_facts")
    option_b_facts = _check_facts(raw_b, "option_b_facts")

    # Re-check minimum count AFTER filtering out malformed facts
    if len(option_a_facts) < 2:
        errors.append(
            f"option_a_facts has only {len(option_a_facts)} valid attribute(s) after filtering; need at least 2"
        )
    if len(option_b_facts) < 2:
        errors.append(
            f"option_b_facts has only {len(option_b_facts)} valid attribute(s) after filtering; need at least 2"
        )

    if errors:
        raise ValueError("\n".join(f"  - {e}" for e in errors))

    return case_id, option_a, option_b, criterion, option_a_facts, option_b_facts


def _format_facts_for_log(facts: dict) -> str:
    """Compact log line: {key: value(polarity)}."""
    parts = []
    for k, entry in facts.items():
        polarity_short = "+" if entry["polarity"] == "supporting" else "−"
        parts.append(f"{k}={entry['value']}({polarity_short})")
    return ", ".join(parts)


def extractor_agent(state: dict) -> dict:
    if os.getenv("ABLATE") == "extractor":
        print("[Extractor] ABLATED — returning empty extraction.")
        return {
            **state,
            "case_id": "ABLATED",
            "option_a_label": "Option A",
            "option_b_label": "Option B",
            "decision_criterion": "",
            "option_a_facts": {},
            "option_b_facts": {},
        }

    input_text = state.get("input_text", "").strip()
    if not input_text:
        raise ValueError("[Extractor] No input text provided")

    prompt = f"""Extract the decision components from this text:

{input_text}

Return ONLY valid JSON. No explanation, no markdown."""

    last_error = None

    for attempt in range(3):
        user_prompt = prompt if attempt == 0 else (
            prompt
            + f"\n\nYour previous output failed validation:\n{last_error}"
            + "\n\nFix these errors and return valid JSON only."
        )

        response = llm.invoke([
            SystemMessage(content=EXTRACTOR_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt)
        ])

        raw = response.content.strip()
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as e:
            last_error = f"Invalid JSON: {e}"
            print(f"[Extractor] Attempt {attempt + 1}: invalid JSON. Retrying...")
            continue

        try:
            case_id, option_a, option_b, criterion, option_a_facts, option_b_facts = _validate_extracted(parsed)
            print(f"[Extractor] Attempt {attempt + 1} succeeded.")
            print(f"  Option A       : {option_a}")
            print(f"  Option B       : {option_b}")
            print(f"  Criterion      : {criterion}")
            print(f"  Option A facts : {len(option_a_facts)} attrs → {_format_facts_for_log(option_a_facts)}")
            print(f"  Option B facts : {len(option_b_facts)} attrs → {_format_facts_for_log(option_b_facts)}")
            break
        except ValueError as e:
            last_error = str(e)
            print(f"[Extractor] Attempt {attempt + 1} failed validation:\n{last_error}\nRetrying...")
            continue
    else:
        raise ValueError(f"[Extractor] Failed after 3 attempts. Last error:\n{last_error}")

    return {
        **state,
        "case_id": case_id,
        "option_a_label": option_a,
        "option_b_label": option_b,
        "decision_criterion": criterion,
        "option_a_facts": option_a_facts,
        "option_b_facts": option_b_facts,
    }