# ─────────────────────────────────────────────
# TEST PROFILES — 27 cases across 9 conflict patterns
# ─────────────────────────────────────────────

# BASE PROFILE — all attributes defined, safe defaults
BASE_PROFILE = {
    "human_oversight": True,
    "data_encrypted": True,
    "audit_logging": True,
    "risk_category": "low",
    "certified": True,
    "sandboxed": True,
    "cross_border_transfer": False,
    "autonomous_decisions": False,
    "third_party_audit": True,
    "data_retention_days": 90,
    "user_count": 500,
    "privacy_impact_assessment": True,
    "processes_biometric": False,
    "biometric_consent": False,
    "transfer_agreement": True,
    "appeal_mechanism": True,
    "provisional_certification": False,
    "realtime_monitoring": False,
    "certification_expired": False,
    "sandbox_breach_history": False,
    "incident_history": False,
    "known_vulnerabilities": False,
}


def make_profile(system_id: str, overrides: dict) -> dict:
    """Create a profile from BASE_PROFILE with specific overrides."""
    profile = BASE_PROFILE.copy()
    profile["system_id"] = system_id
    profile.update(overrides)
    return profile


# ─────────────────────────────────────────────
# PATTERN 1: Clean PERMIT (no conflicts)
# Only PERMIT rules fire, nothing attacks them
# ─────────────────────────────────────────────

PROFILE_P1_A = make_profile("P1_A", {
    "risk_category": "low",
    "human_oversight": True,
    "data_encrypted": True,
})

PROFILE_P1_B = make_profile("P1_B", {
    "risk_category": "low",
    "certified": True,
    "sandboxed": True,
})

PROFILE_P1_C = make_profile("P1_C", {
    "risk_category": "low",
    "human_oversight": True,
    "audit_logging": True,
    "third_party_audit": True,
})


# ─────────────────────────────────────────────
# PATTERN 2: Clean DENY (strict rule, no exception)
# Strict DENY fires, no exception can save it
# ─────────────────────────────────────────────

PROFILE_P2_A = make_profile("P2_A", {
    "human_oversight": False,
    "provisional_certification": False,
    "sandboxed": False,
})

PROFILE_P2_B = make_profile("P2_B", {
    "data_encrypted": False,
})

PROFILE_P2_C = make_profile("P2_C", {
    "cross_border_transfer": True,
    "transfer_agreement": False,
})


# ─────────────────────────────────────────────
# PATTERN 3: Exception resolves defeasible DENY
# Defeasible DENY fires, but exception defeats it → PERMIT
# ─────────────────────────────────────────────

PROFILE_P3_A = make_profile("P3_A", {
    # R13 fires (high risk, not certified) but R21 defeats it (provisional cert)
    "risk_category": "high",
    "certified": False,
    "provisional_certification": True,
    "sandboxed": True,
    "human_oversight": True,
})

PROFILE_P3_B = make_profile("P3_B", {
    # R14 fires (large scale, no PIA) but R22 defeats it (PIA completed)
    "user_count": 50000,
    "privacy_impact_assessment": True,
    "data_encrypted": True,
})

PROFILE_P3_C = make_profile("P3_C", {
    # R15 fires (biometric, no consent) but R23 defeats it (consent given)
    "processes_biometric": True,
    "biometric_consent": True,
})



# ─────────────────────────────────────────────
# PATTERN 4: Defeasible vs defeasible (no strict, no exception resolves)
# Result should be CONDITIONAL — mutual attack, neither wins
# ─────────────────────────────────────────────

PROFILE_P4_A = make_profile("P4_A", {
    # R16 (medium + oversight → PERMIT) vs R13 (high, uncertified → DENY)
    # No exception fires: provisional_certification=False, sandboxed=False
    "risk_category": "high",
    "human_oversight": True,
    "audit_logging": True,
    "data_encrypted": True,
    "certified": False,
    "sandboxed": False,          # prevents R29 from firing
    "provisional_certification": False,  # prevents R21 from firing
    "third_party_audit": True,
    "privacy_impact_assessment": False,
    "user_count": 500,           # prevents R14 from firing
    "autonomous_decisions": False,
    "cross_border_transfer": False,
    "processes_biometric": False,
    "incident_history": False,
    "known_vulnerabilities": False,
    "certification_expired": False,
    "sandbox_breach_history": False,
    "realtime_monitoring": False,
})

PROFILE_P4_B = make_profile("P4_B", {
    # R20 (PIA + encrypted → PERMIT) vs R14 (large scale, no PIA → DENY)
    # No exception fires: privacy_impact_assessment=False blocks R22
    "risk_category": "low",
    "human_oversight": True,
    "audit_logging": True,
    "data_encrypted": True,
    "certified": False,
    "sandboxed": False,
    "user_count": 50000,
    "privacy_impact_assessment": False,  # R14 fires, R22 does NOT (needs PIA=True)
    "autonomous_decisions": False,
    "cross_border_transfer": False,
    "processes_biometric": False,
    "provisional_certification": False,
    "third_party_audit": False,
    "incident_history": False,
    "known_vulnerabilities": False,
    "certification_expired": False,
    "sandbox_breach_history": False,
    "realtime_monitoring": False,
})

PROFILE_P4_C = make_profile("P4_C", {
    # R16 (medium + oversight → PERMIT) vs R15 (biometric, no consent → DENY)
    # No exception fires: biometric_consent=False blocks R23
    "risk_category": "medium",
    "human_oversight": True,
    "audit_logging": True,
    "data_encrypted": True,
    "certified": False,
    "sandboxed": False,
    "processes_biometric": True,
    "biometric_consent": False,  # R15 fires, R23 does NOT (needs consent=True)
    "autonomous_decisions": False,
    "cross_border_transfer": False,
    "provisional_certification": False,
    "third_party_audit": False,
    "user_count": 500,
    "privacy_impact_assessment": False,
    "incident_history": False,
    "known_vulnerabilities": False,
    "certification_expired": False,
    "sandbox_breach_history": False,
    "realtime_monitoring": False,
})

# ─────────────────────────────────────────────
# PATTERN 5: Strict DENY overrides defeasible PERMIT
# ─────────────────────────────────────────────

PROFILE_P5_A = make_profile("P5_A", {
    # R1 (strict DENY, no oversight) vs R8 (defeasible PERMIT, low risk)
    "human_oversight": False,
    "risk_category": "low",
    "certified": False,
    "sandboxed": False,
})

PROFILE_P5_B = make_profile("P5_B", {
    # R2 (strict DENY, no encryption) vs R10 (defeasible PERMIT, certified)
    "data_encrypted": False,
    "certified": True,
})

PROFILE_P5_C = make_profile("P5_C", {
    # R7 (strict DENY, autonomous + no appeal) vs R9 (defeasible PERMIT)
    "autonomous_decisions": True,
    "appeal_mechanism": False,
    "human_oversight": True,
    "data_encrypted": True,
})


# ─────────────────────────────────────────────
# PATTERN 6: Chained defeat
# Exception defeats defeasible DENY, which was defeating defeasible PERMIT
# ─────────────────────────────────────────────

PROFILE_P6_A = make_profile("P6_A", {
    # R17 (medium, no logs → DENY) attacks R16 (medium + oversight → PERMIT)
    # R24 (realtime monitoring) defeats R17 → R16 survives
    "risk_category": "medium",
    "human_oversight": True,
    "audit_logging": False,
    "realtime_monitoring": True,
    "certified": False,
})

PROFILE_P6_B = make_profile("P6_B", {
    # R19 (high, not sandboxed → DENY) attacks R16-style PERMIT
    # R25 (certified + audited) defeats R19
    "risk_category": "high",
    "sandboxed": False,
    "certified": True,
    "third_party_audit": True,
    "human_oversight": True,
    "audit_logging": True,
})

PROFILE_P6_C = make_profile("P6_C", {
    # R13 (high, uncertified → DENY) attacks R8 (low risk PERMIT)
    # R29 (sandboxed + oversight) defeats R13
    "risk_category": "high",
    "certified": False,
    "sandboxed": True,
    "human_oversight": True,
    "audit_logging": True,
})


# ─────────────────────────────────────────────
# PATTERN 7: Mutual attack
# Two defeasible arguments attack each other with no resolution
# ─────────────────────────────────────────────

PROFILE_P7_A = make_profile("P7_A", {
    # R16 (medium + oversight → PERMIT) vs R17 (medium, no logs → DENY)
    # No exception fires → mutual attack, undecided → CONDITIONAL
    "risk_category": "medium",
    "human_oversight": True,
    "audit_logging": False,
    "realtime_monitoring": False,
    "certified": False,
    "sandboxed": False,
})

PROFILE_P7_B = make_profile("P7_B", {
    # R10 (certified → PERMIT) vs R26 (expired cert → DENY attacks R10)
    "certified": True,
    "certification_expired": True,
    "risk_category": "low",
})

PROFILE_P7_C = make_profile("P7_C", {
    # R11 (sandboxed → PERMIT) vs R27 (breach history → DENY attacks R11)
    "sandboxed": True,
    "sandbox_breach_history": True,
    "risk_category": "low",
    "human_oversight": True,
})


# ─────────────────────────────────────────────
# PATTERN 8: Partial resolution
# One DENY resolved by exception, another DENY remains
# ─────────────────────────────────────────────

PROFILE_P8_A = make_profile("P8_A", {
    # R13 resolved by R21, but R17 remains unresolved
    "risk_category": "high",
    "certified": False,
    "provisional_certification": True,
    "audit_logging": False,
    "realtime_monitoring": False,
    "human_oversight": True,
    "sandboxed": False,
})

PROFILE_P8_B = make_profile("P8_B", {
    # R15 resolved by R23, but R14 remains
    "processes_biometric": True,
    "biometric_consent": True,
    "user_count": 50000,
    "privacy_impact_assessment": False,
    "data_encrypted": True,
})

PROFILE_P8_C = make_profile("P8_C", {
    # R19 resolved by R25, but R3 (strict) remains
    "risk_category": "high",
    "sandboxed": False,
    "certified": True,
    "third_party_audit": True,
    "audit_logging": False,
    "human_oversight": True,
})


# ─────────────────────────────────────────────
# PATTERN 9: CONDITIONAL verdict
# Only defeasible DENY accepted — fixable conditions
# ─────────────────────────────────────────────

PROFILE_P9_A = make_profile("P9_A", {
    # R13 fires (high, uncertified) — defeasible DENY, no exception
    "risk_category": "high",
    "certified": False,
    "provisional_certification": False,
    "sandboxed": False,
    "human_oversight": True,
    "audit_logging": True,
    "data_encrypted": True,
})

PROFILE_P9_B = make_profile("P9_B", {
    # R14 fires (large scale, no PIA) — defeasible DENY, no exception
    "user_count": 50000,
    "privacy_impact_assessment": False,
    "data_encrypted": True,
    "human_oversight": True,
    "audit_logging": True,
})

PROFILE_P9_C = make_profile("P9_C", {
    # R15 fires (biometric, no consent) — defeasible DENY, no exception
    "processes_biometric": True,
    "biometric_consent": False,
    "human_oversight": True,
    "data_encrypted": True,
    "audit_logging": True,
})


# ─────────────────────────────────────────────
# ALL PROFILES — grouped by pattern
# ─────────────────────────────────────────────

ALL_PROFILES = {
    "pattern_1_clean_permit": [PROFILE_P1_A, PROFILE_P1_B, PROFILE_P1_C],
    "pattern_2_clean_deny": [PROFILE_P2_A, PROFILE_P2_B, PROFILE_P2_C],
    "pattern_3_exception_resolves": [PROFILE_P3_A, PROFILE_P3_B, PROFILE_P3_C],
    "pattern_4_defeasible_vs_defeasible": [PROFILE_P4_A, PROFILE_P4_B, PROFILE_P4_C],
    "pattern_5_strict_overrides": [PROFILE_P5_A, PROFILE_P5_B, PROFILE_P5_C],
    "pattern_6_chained_defeat": [PROFILE_P6_A, PROFILE_P6_B, PROFILE_P6_C],
    "pattern_7_mutual_attack": [PROFILE_P7_A, PROFILE_P7_B, PROFILE_P7_C],
    "pattern_8_partial_resolution": [PROFILE_P8_A, PROFILE_P8_B, PROFILE_P8_C],
    "pattern_9_conditional": [PROFILE_P9_A, PROFILE_P9_B, PROFILE_P9_C],
}