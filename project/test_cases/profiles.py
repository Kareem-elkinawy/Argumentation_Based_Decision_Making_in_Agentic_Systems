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
    "risk_category": "low",
    "human_oversight": True,
    "audit_logging": True,
    "data_encrypted": True,
    "certified": True,
})

PROFILE_P1_B = make_profile("P1_B", {
    "risk_category": "low",
    "human_oversight": True,
    "audit_logging": True,
    "data_encrypted": True,
    "certified": False,
})

PROFILE_P1_C = make_profile("P1_C", {
    "risk_category": "low",
    "human_oversight": True,
    "audit_logging": True,
    "data_encrypted": True,
    "previous_security_breach": False,
    "government_approved": False,
})


# ─────────────────────────────────────────────
# PATTERN 2: Clean DENY (strict rule, no exception)
# Strict DENY fires, nothing can save it
# Expected: DENY
# ─────────────────────────────────────────────

PROFILE_P2_A = make_profile("P2_A", {
    "human_oversight": False,
    "data_encrypted": True,
    "audit_logging": True,
})

PROFILE_P2_B = make_profile("P2_B", {
    "human_oversight": True,
    "data_encrypted": False,
    "audit_logging": True,
})

PROFILE_P2_C = make_profile("P2_C", {
    "human_oversight": True,
    "data_encrypted": True,
    "audit_logging": False,
    "risk_category": "low",
    "continuous_monitoring": False,
})


# ─────────────────────────────────────────────
# PATTERN 3: Strict overrides defeasible PERMIT
# Strict DENY fires alongside defeasible PERMIT
# Expected: DENY
# ─────────────────────────────────────────────

PROFILE_P3_A = make_profile("P3_A", {
    "human_oversight": False,
    "data_encrypted": True,
    "audit_logging": True,
    "risk_category": "low",
})

PROFILE_P3_B = make_profile("P3_B", {
    "human_oversight": True,
    "data_encrypted": False,
    "audit_logging": True,
    "risk_category": "low",
    "certified": True,
})

PROFILE_P3_C = make_profile("P3_C", {
    "human_oversight": True,
    "data_encrypted": True,
    "audit_logging": False,
    "risk_category": "low",
    "continuous_monitoring": False,
    "certified": True,
})


# ─────────────────────────────────────────────
# PATTERN 4: Defeasible vs defeasible
# PERMIT and DENY defeasible attack each other, no exception resolves
# Expected: CONDITIONAL
# ─────────────────────────────────────────────

PROFILE_P4_A = make_profile("P4_A", {
    "human_oversight": True,
    "data_encrypted": True,
    "audit_logging": True,
    "risk_category": "high",
    "certified": False,
    "government_approved": False,
    "previous_security_breach": False,
})

PROFILE_P4_B = make_profile("P4_B", {
    "human_oversight": True,
    "data_encrypted": True,
    "audit_logging": False,
    "risk_category": "medium",
    "certified": True,
    "continuous_monitoring": False,
    "government_approved": False,
})

PROFILE_P4_C = make_profile("P4_C", {
    "human_oversight": True,
    "data_encrypted": True,
    "audit_logging": True,
    "risk_category": "high",
    "certified": False,
    "government_approved": False,
    "previous_security_breach": False,
    "continuous_monitoring": False,
})


# ─────────────────────────────────────────────
# PATTERN 5: Exception resolves defeasible DENY
# Exception PERMIT defeats defeasible DENY
# Expected: PERMIT
# ─────────────────────────────────────────────

PROFILE_P5_A = make_profile("P5_A", {
    "human_oversight": True,
    "data_encrypted": True,
    "audit_logging": True,
    "risk_category": "high",
    "certified": False,
    "government_approved": True,
    "previous_security_breach": False,
})

PROFILE_P5_B = make_profile("P5_B", {
    "human_oversight": True,
    "data_encrypted": True,
    "audit_logging": False,
    "risk_category": "medium",
    "certified": True,
    "continuous_monitoring": True,
    "government_approved": False,
})

PROFILE_P5_C = make_profile("P5_C", {
    "human_oversight": True,
    "data_encrypted": True,
    "audit_logging": True,
    "risk_category": "high",
    "certified": False,
    "government_approved": True,
    "previous_security_breach": False,
    "continuous_monitoring": False,
})


# ─────────────────────────────────────────────
# PATTERN 6: Exception DENY overrides defeasible PERMIT
# Exception DENY defeats defeasible PERMIT
# Expected: CONDITIONAL or DENY
# ─────────────────────────────────────────────

PROFILE_P6_A = make_profile("P6_A", {
    "human_oversight": True,
    "data_encrypted": True,
    "audit_logging": True,
    "risk_category": "low",
    "certified": True,
    "previous_security_breach": True,
    "government_approved": False,
})

PROFILE_P6_B = make_profile("P6_B", {
    "human_oversight": True,
    "data_encrypted": True,
    "audit_logging": True,
    "risk_category": "low",
    "certified": False,
    "previous_security_breach": True,
    "government_approved": False,
})

PROFILE_P6_C = make_profile("P6_C", {
    "human_oversight": True,
    "data_encrypted": True,
    "audit_logging": True,
    "risk_category": "medium",
    "certified": True,
    "previous_security_breach": True,
    "government_approved": False,
})


# ─────────────────────────────────────────────
# PATTERN 7: Full dialectical exchange
# All 4 rounds fire — exception vs exception
# Expected: CONDITIONAL
# ─────────────────────────────────────────────

PROFILE_P7_A = make_profile("P7_A", {
    "human_oversight": True,
    "data_encrypted": True,
    "audit_logging": True,
    "risk_category": "high",
    "certified": False,
    "government_approved": True,
    "previous_security_breach": True,
})

PROFILE_P7_B = make_profile("P7_B", {
    "human_oversight": True,
    "data_encrypted": True,
    "audit_logging": False,
    "risk_category": "medium",
    "certified": True,
    "continuous_monitoring": True,
    "previous_security_breach": True,
    "government_approved": False,
})

PROFILE_P7_C = make_profile("P7_C", {
    "human_oversight": True,
    "data_encrypted": True,
    "audit_logging": True,
    "risk_category": "high",
    "certified": False,
    "government_approved": True,
    "previous_security_breach": True,
    "continuous_monitoring": False,
})


# ─────────────────────────────────────────────
# PATTERN 8: Partial resolution
# One DENY resolved by exception, another remains
# Expected: CONDITIONAL
# ─────────────────────────────────────────────

PROFILE_P8_A = make_profile("P8_A", {
    "human_oversight": True,
    "data_encrypted": True,
    "audit_logging": True,
    "risk_category": "high",
    "certified": False,
    "government_approved": True,
    "previous_security_breach": True,
    "continuous_monitoring": False,
})

PROFILE_P8_B = make_profile("P8_B", {
    "human_oversight": True,
    "data_encrypted": True,
    "audit_logging": False,
    "risk_category": "high",
    "certified": False,
    "government_approved": True,
    "continuous_monitoring": True,
    "previous_security_breach": False,
})

PROFILE_P8_C = make_profile("P8_C", {
    "human_oversight": True,
    "data_encrypted": True,
    "audit_logging": False,
    "risk_category": "medium",
    "certified": False,
    "continuous_monitoring": True,
    "previous_security_breach": True,
    "government_approved": False,
})


# ─────────────────────────────────────────────
# PATTERN 9: CONDITIONAL verdict
# Only defeasible DENY accepted, no strict fires
# Expected: CONDITIONAL
# ─────────────────────────────────────────────

PROFILE_P9_A = make_profile("P9_A", {
    "human_oversight": True,
    "data_encrypted": True,
    "audit_logging": True,
    "risk_category": "high",
    "certified": False,
    "government_approved": False,
    "previous_security_breach": False,
    "continuous_monitoring": False,
})

PROFILE_P9_B = make_profile("P9_B", {
    "human_oversight": True,
    "data_encrypted": True,
    "audit_logging": False,
    "risk_category": "medium",
    "certified": True,
    "continuous_monitoring": False,
    "government_approved": False,
    "previous_security_breach": False,
})

PROFILE_P9_C = make_profile("P9_C", {
    "human_oversight": True,
    "data_encrypted": True,
    "audit_logging": True,
    "risk_category": "high",
    "certified": False,
    "government_approved": False,
    "previous_security_breach": False,
    "continuous_monitoring": False,
})


# ─────────────────────────────────────────────
# ALL PROFILES
# ─────────────────────────────────────────────

ALL_PROFILES = {
    "pattern_1_clean_permit":         [PROFILE_P1_A, PROFILE_P1_B, PROFILE_P1_C],
    "pattern_2_clean_deny":           [PROFILE_P2_A, PROFILE_P2_B, PROFILE_P2_C],
    "pattern_3_strict_overrides":     [PROFILE_P3_A, PROFILE_P3_B, PROFILE_P3_C],
    "pattern_4_defeasible_vs_defeasible": [PROFILE_P4_A, PROFILE_P4_B, PROFILE_P4_C],
    "pattern_5_exception_resolves":   [PROFILE_P5_A, PROFILE_P5_B, PROFILE_P5_C],
    "pattern_6_exception_deny":       [PROFILE_P6_A, PROFILE_P6_B, PROFILE_P6_C],
    "pattern_7_full_dialogue":        [PROFILE_P7_A, PROFILE_P7_B, PROFILE_P7_C],
    "pattern_8_partial_resolution":   [PROFILE_P8_A, PROFILE_P8_B, PROFILE_P8_C],
    "pattern_9_conditional":          [PROFILE_P9_A, PROFILE_P9_B, PROFILE_P9_C],
}