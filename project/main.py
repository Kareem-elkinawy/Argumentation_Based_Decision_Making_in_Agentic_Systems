import sys
from graph import app
from test_cases.profiles import ALL_PROFILES


# ─────────────────────────────────────────────
# INITIAL STATE TEMPLATE
# ─────────────────────────────────────────────

def make_initial_state(profile: dict) -> dict:
    return {
        "profile": profile,
        "permit_arguments": [],
        "deny_arguments": [],
        "all_arguments": [],
        "attack_relations": [],
        "accepted_arguments": [],
        "defeated_arguments": [],
        "defeat_trace": [],
        "verdict": None,
        "justification": None,
        "conditions": [],
    }


# ─────────────────────────────────────────────
# RUN A SINGLE PROFILE
# ─────────────────────────────────────────────

def run_profile(profile: dict) -> dict:
    """Run a single profile through the full pipeline."""
    state = make_initial_state(profile)
    result = app.invoke(state)
    return result


# ─────────────────────────────────────────────
# PRINT RESULT
# ─────────────────────────────────────────────

def print_result(profile: dict, result: dict):
    system_id = profile.get("system_id", "UNKNOWN")
    print(f"\n{'='*60}")
    print(f"SYSTEM        : {system_id}")
    print(f"VERDICT       : {result['verdict']}")
    if result["conditions"]:
        print(f"CONDITIONS    : {result['conditions']}")
    print(f"ACCEPTED ARGS : {[a.id for a in result['accepted_arguments']]}")
    print(f"DEFEATED ARGS : {[a.id for a in result['defeated_arguments']]}")
    print(f"JUSTIFICATION : {result['justification']}")
    print(f"{'='*60}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    # Run all profiles if no argument given
    # Run single pattern if pattern name passed as argument
    # e.g. python main.py pattern_1_clean_permit

    if len(sys.argv) > 1:
        pattern_name = sys.argv[1]
        if pattern_name not in ALL_PROFILES:
            print(f"Unknown pattern: {pattern_name}")
            print(f"Available: {list(ALL_PROFILES.keys())}")
            sys.exit(1)
        patterns = {pattern_name: ALL_PROFILES[pattern_name]}
    else:
        patterns = ALL_PROFILES

    for pattern_name, profiles in patterns.items():
        print(f"\n\n{'#'*60}")
        print(f"# PATTERN: {pattern_name}")
        print(f"{'#'*60}")
        for profile in profiles:
            result = run_profile(profile)
            print_result(profile, result)