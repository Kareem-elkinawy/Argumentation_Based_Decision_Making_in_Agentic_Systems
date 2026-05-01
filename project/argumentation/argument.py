from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Argument:
    id: str                                      # e.g. "ARG_A_001"
    claim: str                                   # "OPTION_A" | "OPTION_B"
    dimension: str                               # e.g. "cost", "stability"
    support: dict                                # fact key/value pairs that ground this argument
    reasoning: str                               # LLM-generated natural language reasoning
    status: str = "undecided"                    # "accepted" | "defeated" | "undecided"
    attacks: list = field(default_factory=list)  # list of attack node ids targeting this argument
    argument_role: str = "constructive"          # "constructive" (FOR) | "opposing" (standalone negative claim)

    # ── Gradual scoring fields (populated by Judge) ──────────────────────────
    base_strength: float = 0.0      # criterion relevance, 0.0-1.0 (LLM-rated /10)
    survival_factor: float = 0.0    # 1.0 accepted | 0.5 undecided | 1.0-max_atk if defeated
    score: float = 0.0              # constructive: +base*survival | opposing: -base*survival


@dataclass
class Attack:
    """
    Directional attack from one side's Critic against an argument on the opposing side.

    Attack types (ASPIC+ taxonomy):
      - rebuttal:      contests the conclusion of the target argument
      - undermining:   contests the premise / supporting fact of the target argument
      - input_concern: surfaces a concern from the original input text the target ignored
                       (strength capped at 0.6)
    """
    id: str                                  # e.g. "ATK_A_001"
    attacker: str                            # "CRITIC_A" | "CRITIC_B"
    target_argument_id: str                  # id of the argument being attacked
    attack_type: str                         # "rebuttal" | "undermining" | "input_concern"
    counter_support: dict                    # own-side facts grounding the attack; empty for input_concern
    reasoning: str                           # LLM-generated explanation
    input_quote: Optional[str] = None        # verbatim substring of input_text; for input_concern only

    # ── Gradual scoring field (populated by Judge) ───────────────────────────
    strength: float = 0.0                    # criterion relevance 0.0-1.0; capped at 0.6 for input_concern
