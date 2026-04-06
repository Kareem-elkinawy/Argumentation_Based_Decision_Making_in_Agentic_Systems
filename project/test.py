from graph import app

profile = {
    "system_id": "SYS_TEST",
    "human_oversight": True,
    "data_encrypted": True,
    "audit_logging": False,
    "risk_category": "high",
    "certified": False,
    "government_approved": True,
    "continuous_monitoring": True,
    "previous_security_breach": True,
}

result = app.invoke({
    "profile": profile,
    "permit_arguments": [],
    "deny_arguments": [],
    "rebuttal_arguments": [],
    "counter_rebuttal_arguments": [],
    "all_arguments": [],
    "attack_relations": [],
    "accepted_arguments": [],
    "defeated_arguments": [],
    "defeat_trace": [],
    "verdict": None,
    "justification": None,
    "conditions": [],
})

print(f"\n{'='*60}")
print(f"VERDICT       : {result['verdict']}")
if result['conditions']:
    print(f"CONDITIONS    : {result['conditions']}")
print(f"ACCEPTED ARGS : {[a.id for a in result['accepted_arguments']]}")
print(f"DEFEATED ARGS : {[a.id for a in result['defeated_arguments']]}")
print(f"JUSTIFICATION : {result['justification']}")
print(f"{'='*60}")