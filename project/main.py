import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from graph import app


def make_initial_state(text: str) -> dict:
    return {
        "input_text": text,
        "case_id": "",
        "option_a_label": "",
        "option_b_label": "",
        "decision_criterion": "",
        "option_a_facts": {},
        "option_b_facts": {},
        "option_a_arguments": [],
        "option_b_arguments": [],
        "critic_a_attacks": [],
        "critic_b_attacks": [],
        "opposing_claims": [],
        "all_arguments": [],
        "all_attacks": [],
        "all_opposing_claims": [],
        "attack_relations": [],
        "accepted_arguments": [],
        "defeated_arguments": [],
        "defeat_trace": [],
        "decision": None,
        "decision_label": None,
        "justification": None,
        "option_a_total_score": None,
        "option_b_total_score": None,
    }


def run(text: str) -> dict:
    state = make_initial_state(text)
    return app.invoke(state)


def _print_attack_detail(atk):
    """Verbose terminal print for a single Attack object."""
    print(f"  [{atk.id}] type={atk.attack_type} | attacker={atk.attacker} | target={atk.target_argument_id}")
    print(f"    strength : {atk.strength:.2f} (display={round(atk.strength * 100)})")
    if atk.attack_type == "input_concern":
        print(f"    input_quote: \"{atk.input_quote}\"")
    else:
        print(f"    counter_support: {atk.counter_support}")
    print(f"    reasoning  : {atk.reasoning}")


def _print_argument_detail(arg):
    """Verbose terminal print for a single Argument object."""
    print(f"  [{arg.id}] side={arg.claim} | dimension={arg.dimension} | status={arg.status}")
    print(f"    base_strength : {arg.base_strength:.2f} (display={round(arg.base_strength * 100)})")
    print(f"    survival_factor: {arg.survival_factor:.2f}")
    print(f"    final_score    : {arg.score:.2f} (display={round(arg.score * 100)})")
    print(f"    support  : {arg.support}")
    print(f"    reasoning: {arg.reasoning}")


def print_result(result: dict):
    print(f"\n{'='*70}")
    print(f"CASE          : {result.get('case_id', 'N/A')}")
    print(f"OPTION A      : {result.get('option_a_label')}")
    print(f"OPTION B      : {result.get('option_b_label')}")
    print(f"CRITERION     : {result.get('decision_criterion')}")
    print(f"OPTION A FACTS: {result.get('option_a_facts', {})}")
    print(f"OPTION B FACTS: {result.get('option_b_facts', {})}")
    print(f"{'─'*70}")

    # Detailed argument breakdown
    print(f"\n── ARGUMENTS ──")
    for arg in result.get("all_arguments", []):
        _print_argument_detail(arg)

    # Detailed attack breakdown
    attacks = result.get("all_attacks", [])
    if attacks:
        print(f"\n── ATTACKS ──")
        for atk in attacks:
            _print_attack_detail(atk)

    opposing = result.get("all_opposing_claims", [])
    if opposing:
        print(f"\n── OPPOSING CLAIMS (standalone negative evidence) ──")
        for opp in opposing:
            print(f"  [{opp.id}] against {opp.claim} | dimension={opp.dimension}")
            print(f"    base_strength : {opp.base_strength:.2f} (display={round(opp.base_strength * 100)})")
            print(f"    score (penalty): {opp.score:.2f} (display={round(opp.score * 100)})")
            print(f"    support  : {opp.support}")
            print(f"    reasoning: {opp.reasoning}")

    print(f"\n{'─'*70}")
    total_a = result.get("option_a_total_score") or 0.0
    total_b = result.get("option_b_total_score") or 0.0
    print(f"OPTION A TOTAL: {total_a:.2f} (display={round(total_a * 100)})")
    print(f"OPTION B TOTAL: {total_b:.2f} (display={round(total_b * 100)})")
    print(f"DECISION      : {result.get('decision')} — {result.get('decision_label')}")
    print(f"\nJUSTIFICATION : {result.get('justification')}")
    print(f"{'='*70}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:])
    else:
        print("Argumentation-Based Decision System")
        print("Describe your decision problem (press Enter twice to submit):\n")
        lines = []
        while True:
            line = input()
            if line == "" and lines:
                break
            lines.append(line)
        text = "\n".join(lines)

    if not text.strip():
        print("No input provided.")
        sys.exit(1)

    result = run(text)
    print_result(result)
