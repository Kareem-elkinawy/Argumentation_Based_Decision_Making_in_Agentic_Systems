from typing import TypedDict, List, Dict, Any, Optional, Annotated
from argumentation.argument import Argument
import operator


class ArgumentationState(TypedDict):
    # ── Input ──────────────────────────────────────────────
    input_text: str

    # ── Extracted by extractor agent ───────────────────────
    case_id: str
    option_a_label: str
    option_b_label: str
    decision_criterion: str
    option_a_facts: Dict[str, Any]   # facts specific to Option A {key: {value, polarity}}
    option_b_facts: Dict[str, Any]   # facts specific to Option B {key: {value, polarity}}

    # ── Round 1: parallel advocates ────────────────────────
    option_a_arguments: Annotated[List, operator.add]
    option_b_arguments: Annotated[List, operator.add]

    # ── Round 2: parallel critics ───────────────────────────
    # Phase 1: attacks against opposing FOR arguments
    critic_a_attacks: Annotated[List, operator.add]
    critic_b_attacks: Annotated[List, operator.add]
    # Phase 2: opposing claims from unused opponent opposing facts
    # opposing_claims are Argument objects with argument_role="opposing"
    # claim="OPTION_A" means this claim is AGAINST Option A (negative evidence against A)
    # claim="OPTION_B" means this claim is AGAINST Option B (negative evidence against B)
    opposing_claims: Annotated[List, operator.add]

    # ── Conflict resolution ────────────────────────────────
    all_arguments: List        # constructive arguments only (FOR arguments)
    all_attacks: List          # Attack objects from both critics
    all_opposing_claims: List  # opposing Argument objects (negative claims)
    attack_relations: List     # (attacker_id, target_id) tuples for the graph
    accepted_arguments: List
    defeated_arguments: List
    defeat_trace: List[Dict]

    # ── Output ─────────────────────────────────────────────
    decision: Optional[str]              # "OPTION_A" | "OPTION_B" | "UNDECIDED"
    decision_label: Optional[str]
    justification: Optional[str]
    option_a_total_score: Optional[float]
    option_b_total_score: Optional[float]
