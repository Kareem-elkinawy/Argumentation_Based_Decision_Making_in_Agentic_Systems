from typing import TypedDict, Optional
from argumentation.argument import Argument


class ArgumentationState(TypedDict):
    profile: dict

    # Round 1 — initial arguments
    permit_arguments: list[Argument]            # Proposer Round 1
    deny_arguments: list[Argument]              # Critic Round 1

    # Round 2 — rebuttals
    rebuttal_arguments: list[Argument]          # Proposer Round 2 (exception PERMIT)
    counter_rebuttal_arguments: list[Argument]  # Critic Round 2 (exception DENY)

    # Conflict resolution
    all_arguments: list[Argument]
    attack_relations: list[tuple]
    accepted_arguments: list[Argument]
    defeated_arguments: list[Argument]
    defeat_trace: list[dict]

    # Output
    verdict: Optional[str]
    justification: Optional[str]
    conditions: list[str]