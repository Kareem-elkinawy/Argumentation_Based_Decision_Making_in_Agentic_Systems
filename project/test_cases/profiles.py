# ─────────────────────────────────────────────
# BASE PROFILE — safe defaults
# ─────────────────────────────────────────────

BASE_PROFILE = {
    "human_oversight": True,
    "data_encrypted": True,
    "audit_logging": True,
    "risk_category": "low",
    "certified": True,
    "government_approved": False,
    "continuous_monitoring": False,
    "previous_security_breach": False,
}


def make_profile(system_id: str, overrides: dict) -> dict:
    profile = BASE_PROFILE.copy()
    profile["system_id"] = system_id
    profile.update(overrides)
    return profile


# ─────────────────────────────────────────────
# PATTERN 1: Clean PERMIT
# Only PERMIT rules fire, no DENY
# Expected: PERMIT
# ─────────────────────────────────────────────

PROFILE_P1_A = make_profile("P1_A", {
})

PROFILE_P1_B = make_profile("P1_B", {
    "certified": False,
})

PROFILE_P1_C = make_profile("P1_C", {
    "risk_category": "medium",
})


# ─────────────────────────────────────────────
# PATTERN 2: Clean DENY (strict rule, no exception)
# Strict DENY fires, nothing can save it
# Expected: DENY
# ─────────────────────────────────────────────

PROFILE_P2_A = make_profile("P2_A", {
    "human_oversight": False,
})

PROFILE_P2_B = make_profile("P2_B", {
    "data_encrypted": False,
})


# ─────────────────────────────────────────────
# PATTERN 4: Defeasible vs defeasible
# PERMIT and DENY defeasible attack each other, no exception resolves
# Expected: CONDITIONAL
# ─────────────────────────────────────────────

PROFILE_P4_A = make_profile("P4_A", {
    "risk_category": "high",
    "certified": False,
})

PROFILE_P4_B = make_profile("P4_B", {
    "audit_logging": False,
})


# ─────────────────────────────────────────────
# PATTERN 5: Exception resolves defeasible DENY
# Exception PERMIT defeats defeasible DENY
# Expected: PERMIT
# ─────────────────────────────────────────────

PROFILE_P5_A = make_profile("P5_A", {
    "risk_category": "high",
    "certified": False,
    "government_approved": True,
})

PROFILE_P5_B = make_profile("P5_B", {
    "audit_logging": False,
    "continuous_monitoring": True,
})



# ─────────────────────────────────────────────
# PATTERN 6: Exception DENY overrides defeasible PERMIT
# Exception DENY defeats defeasible PERMIT
# Expected: CONDITIONAL or DENY
# ─────────────────────────────────────────────

PROFILE_P6_A = make_profile("P6_A", {
    "previous_security_breach": True,
})

PROFILE_P6_B = make_profile("P6_B", {
    "risk_category": "medium",
    "previous_security_breach": True,
})


# ─────────────────────────────────────────────
# PATTERN 7: Full dialectical exchange
# All 4 rounds fire — exception vs exception
# Expected: CONDITIONAL
# ─────────────────────────────────────────────

PROFILE_P7_A = make_profile("P7_A", {
    "risk_category": "high",
    "certified": False,
    "government_approved": True,
    "previous_security_breach": True,
})

PROFILE_P7_B = make_profile("P7_B", {
    "audit_logging": False,
    "continuous_monitoring": True,
    "previous_security_breach": True,
})



# ─────────────────────────────────────────────
# PATTERN 8: Partial resolution
# One DENY resolved by exception, another remains
# Expected: CONDITIONAL
# ─────────────────────────────────────────────


PROFILE_P8_B = make_profile("P8_B", {
    "audit_logging": False,
    "risk_category": "medium",
    "continuous_monitoring": True,
    "previous_security_breach": True,
})

PROFILE_P8_C = make_profile("P8_C", {
    "audit_logging": False,
    "risk_category": "high",
    "certified": False,
    "government_approved": True,
})


# ─────────────────────────────────────────────
# ALL PROFILES
# ─────────────────────────────────────────────

ALL_PROFILES = {
    "pattern_1_clean_permit":         [PROFILE_P1_A, PROFILE_P1_B, PROFILE_P1_C],
    "pattern_2_clean_deny":           [PROFILE_P2_A, PROFILE_P2_B],
    "pattern_4_defeasible_vs_defeasible": [PROFILE_P4_A, PROFILE_P4_B],
    "pattern_5_exception_resolves":   [PROFILE_P5_A, PROFILE_P5_B],
    "pattern_6_exception_deny":       [PROFILE_P6_A, PROFILE_P6_B],
    "pattern_7_full_dialogue":        [PROFILE_P7_A, PROFILE_P7_B],
    "pattern_8_partial_resolution":   [PROFILE_P8_B, PROFILE_P8_C],
}