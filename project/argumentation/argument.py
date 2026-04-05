from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Argument:
    id: str
    rule_id: str
    rule_type: str                                  # "strict" | "defeasible" | "exception"
    claim: str                                      # "PERMIT" | "DENY"
    scope: str                                      # "oversight" | "encryption" | "audit" | "risk"
    support: dict                                   # profile attributes that triggered this argument
    description: str                                # rule description
    justification: Optional[str] = None             # LLM-generated reasoning
    status: str = "undecided"                       # "accepted" | "defeated" | "undecided"
    attacks: list = field(default_factory=list)     # list of argument ids this attacks