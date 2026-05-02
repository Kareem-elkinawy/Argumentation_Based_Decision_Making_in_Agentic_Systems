from argumentation.argument import Argument


def _fact_value(fact_entry):
    """Extract the scalar value from a fact entry, supporting both legacy and polarity formats.

    - New format: {"value": ..., "polarity": "supporting"|"opposing"} → return ["value"]
    - Legacy format: scalar → return as-is
    """
    if isinstance(fact_entry, dict) and "value" in fact_entry:
        return fact_entry["value"]
    return fact_entry


def _values_match(stored, llm_returned) -> bool:
    """Lenient equality check for fact values coming back from the LLM.

    Handles two common LLM mistakes:
    - String casing: "Low" vs "low"
    - Numeric-as-string: "42" vs 42
    """
    if stored == llm_returned:
        return True
    # string case-insensitive
    if isinstance(stored, str) and isinstance(llm_returned, str):
        return stored.lower() == llm_returned.lower()
    # LLM returned a string for a numeric fact
    if isinstance(stored, (int, float)) and isinstance(llm_returned, str):
        try:
            return stored == type(stored)(llm_returned)
        except (ValueError, TypeError):
            return False
    return False


def _fact_polarity(fact_entry):
    """Extract polarity if present, else default to 'supporting'."""
    if isinstance(fact_entry, dict) and "polarity" in fact_entry:
        return fact_entry["polarity"]
    return "supporting"


def validate_argument(claim: str, dimension: str, support: dict, case_facts: dict) -> bool:
    """
    Validate that an LLM-constructed argument is grounded in case_facts.
    - claim must be OPTION_A or OPTION_B
    - dimension must be a non-empty string
    - every key in support must exist in case_facts
    - every value in support must match case_facts[k]["value"] (polarity-aware)
    - every cited fact must have polarity="supporting" (opposing facts cannot support FOR arguments)
    Returns True if valid, False otherwise.
    """
    if claim not in ("OPTION_A", "OPTION_B"):
        return False
    if not dimension or not isinstance(dimension, str):
        return False
    if not support:
        return False
    for attr, val in support.items():
        if attr not in case_facts:
            return False
        if not _values_match(_fact_value(case_facts[attr]), val):
            return False
        if _fact_polarity(case_facts[attr]) != "supporting":
            return False
    return True


def build_argument(claim: str, dimension: str, support: dict, reasoning: str, index: int) -> Argument:
    """
    Build a validated Argument object.
    ID: ARG_A_001 for OPTION_A, ARG_B_001 for OPTION_B.
    """
    side = "A" if claim == "OPTION_A" else "B"
    return Argument(
        id=f"ARG_{side}_{index:03d}",
        claim=claim,
        dimension=dimension,
        support=support,
        reasoning=reasoning,
    )
