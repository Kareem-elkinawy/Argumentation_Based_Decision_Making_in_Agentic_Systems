# ─────────────────────────────────────────────
# STRICT RULES (R1–R2)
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
]
# ─────────────────────────────────────────────
# DEFEASIBLE RULES (R3–R8)
# Can be defeated by exceptions or stronger arguments
# ─────────────────────────────────────────────
DEFEASIBLE_RULES = [
    {
        "id": "R3",
        "type": "defeasible",        
        "claim": "DENY",
        "scope": "audit",
        "conditions": [
            {"attribute": "audit_logging", "operator": "eq", "value": False}
        ],
        "description": "System lacks audit logging"
    },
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
        "claim": "PERMIT",
        "scope": "encryption",
        "conditions": [
            {"attribute": "data_encrypted", "operator": "eq", "value": True}
        ],
        "description": "System encrypting sensitive data meets data protection requirements"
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
            {"attribute": "government_approved", "operator": "eq", "value": True}
        ],
        "description": "Government approved systems are exempt from high-risk denial"
    },
    {
        "id": "R10",
        "type": "exception",
        "claim": "PERMIT",
        "scope": "audit",
        "attacks_rule": "R3",
        "conditions": [
            {"attribute": "continuous_monitoring", "operator": "eq", "value": True}
        ],
        "description": "Continuous monitoring compensates for missing audit logs"
    },
    {
        "id": "R11",
        "type": "exception",
        "claim": "DENY",
        "scope": "oversight",
        "attacks_rule": "R4",
        "conditions": [
            {"attribute": "previous_security_breach", "operator": "eq", "value": True}
        ],
        "description": "Previous security breach invalidates oversight compliance claim"
    },
    {
        "id": "R12",
        "type": "exception",
        "claim": "DENY",
        "scope": "encryption",
        "attacks_rule": "R7",
        "conditions": [
            {"attribute": "encryption_key_compromised", "operator": "eq", "value": True}
        ],
        "description": "Compromised encryption keys invalidate data protection compliance"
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
    "human_oversight",           # bool
    "data_encrypted",            # bool
    "audit_logging",             # bool
    "risk_category",             # "low" | "medium" | "high"
    "certified",                 # bool
    "government_approved",       # bool — system has government approval
    "continuous_monitoring",     # bool — system has continuous monitoring
    "previous_security_breach",  # bool — system has history of security breach
    "encryption_key_compromised",  # bool — encryption keys have been compromised
]