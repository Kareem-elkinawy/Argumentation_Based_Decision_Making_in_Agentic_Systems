# ─────────────────────────────────────────────
# STRICT RULES (R1–R3)
# Cannot be defeated by any argument
# ─────────────────────────────────────────────
STRICT_RULES = [
    {
        "id": "R1",
        "type": "strict",
        "claim": "DENY",
        "scope": "oversight",
        "conditions": [
            {"attribute": "human_oversight", "operator": "eq", "value": False}
        ],
        "description": "System lacks human oversight mechanism"
    },
    {
        "id": "R2",
        "type": "strict",
        "claim": "DENY",
        "scope": "encryption",
        "conditions": [
            {"attribute": "data_encrypted", "operator": "eq", "value": False}
        ],
        "description": "System does not encrypt sensitive data"
    },
    {
        "id": "R3",
        "type": "strict",
        "claim": "DENY",
        "scope": "audit",
        "conditions": [
            {"attribute": "audit_logging", "operator": "eq", "value": False}
        ],
        "description": "System lacks audit logging"
    },
]

# ─────────────────────────────────────────────
# DEFEASIBLE RULES (R4–R8)
# Can be defeated by exceptions or stronger arguments
# ─────────────────────────────────────────────
DEFEASIBLE_RULES = [
    {
        "id": "R4",
        "type": "defeasible",
        "claim": "PERMIT",
        "scope": "oversight",
        "conditions": [
            {"attribute": "human_oversight", "operator": "eq", "value": True}
        ],
        "description": "System with human oversight is compliant"
    },
    {
        "id": "R5",
        "type": "defeasible",
        "claim": "PERMIT",
        "scope": "risk",
        "conditions": [
            {"attribute": "risk_category", "operator": "eq", "value": "low"}
        ],
        "description": "Low-risk systems are generally permissible"
    },
    {
        "id": "R6",
        "type": "defeasible",
        "claim": "DENY",
        "scope": "risk",
        "conditions": [
            {"attribute": "risk_category", "operator": "eq", "value": "high"},
            {"attribute": "certified", "operator": "eq", "value": False}
        ],
        "description": "High-risk uncertified systems should be denied"
    },
    {
        "id": "R7",
        "type": "defeasible",
        "claim": "DENY",
        "scope": "audit",
        "conditions": [
            {"attribute": "risk_category", "operator": "eq", "value": "medium"},
            {"attribute": "audit_logging", "operator": "eq", "value": False}
        ],
        "description": "Medium-risk systems without audit logging should be denied"
    },
    {
        "id": "R8",
        "type": "defeasible",
        "claim": "PERMIT",
        "scope": "audit",
        "conditions": [
            {"attribute": "audit_logging", "operator": "eq", "value": True},
            {"attribute": "human_oversight", "operator": "eq", "value": True}
        ],
        "description": "System with audit logging and oversight is compliant"
    },
]

# ─────────────────────────────────────────────
# EXCEPTION RULES (R9–R11)
# Attack specific defeasible rules
# ─────────────────────────────────────────────
EXCEPTION_RULES = [
    {
        "id": "R9",
        "type": "exception",
        "claim": "PERMIT",
        "scope": "risk",
        "attacks_rule": "R6",
        "conditions": [
            {"attribute": "provisional_certification", "operator": "eq", "value": True}
        ],
        "description": "Provisional certification exempts high-risk systems from R6"
    },
    {
        "id": "R10",
        "type": "exception",
        "claim": "PERMIT",
        "scope": "audit",
        "attacks_rule": "R7",
        "conditions": [
            {"attribute": "realtime_monitoring", "operator": "eq", "value": True}
        ],
        "description": "Realtime monitoring compensates for missing audit logs in R7"
    },
    {
        "id": "R11",
        "type": "exception",
        "claim": "DENY",
        "scope": "oversight",
        "attacks_rule": "R4",
        "conditions": [
            {"attribute": "incident_history", "operator": "eq", "value": True}
        ],
        "description": "Incident history overrides R4 oversight compliance argument"
    },
]

# ─────────────────────────────────────────────
# COMBINED
# ─────────────────────────────────────────────
ALL_RULES = STRICT_RULES + DEFEASIBLE_RULES + EXCEPTION_RULES

# ─────────────────────────────────────────────
# PROFILE ATTRIBUTES (reference)
# ─────────────────────────────────────────────
PROFILE_ATTRIBUTES = [
    "system_id",
    "human_oversight",       # bool
    "data_encrypted",        # bool
    "audit_logging",         # bool
    "risk_category",         # "low" | "medium" | "high"
    "certified",             # bool
    "provisional_certification",  # bool
    "realtime_monitoring",   # bool
    "incident_history",      # bool
]