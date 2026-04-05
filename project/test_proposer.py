from agents.proposer import proposer_agent
from agents.critic import critic_agent
from agents.proposer_rebuttal import proposer_rebuttal_agent
from agents.critic_rebuttal import critic_rebuttal_agent

# Profile where Critic can counter-rebut:
# incident_history=True → R11 fires → attacks R4 (Proposer's oversight argument)
profile = {
    "system_id": "SYS_001",
    "human_oversight": True,
    "data_encrypted": True,
    "audit_logging": True,
    "risk_category": "high",
    "certified": False,
    "provisional_certification": True,
    "realtime_monitoring": False,
    "incident_history": True,
}

state = {"profile": profile}
state.update(proposer_agent(state))
state.update(critic_agent(state))
state.update(proposer_rebuttal_agent(state))
state.update(critic_rebuttal_agent(state))

print(f"\n--- Argumentation Summary ---")
print(f"PERMIT args     : {[a.id for a in state['permit_arguments']]}")
print(f"DENY args       : {[a.id for a in state['deny_arguments']]}")
print(f"Rebuttals       : {[a.id for a in state['rebuttal_arguments']]}")
print(f"Counter-rebuttals: {[a.id for a in state['counter_rebuttal_arguments']]}")
for arg in state['counter_rebuttal_arguments']:
    print(f"\n  {arg.id} ({arg.rule_type}): {arg.description}")
    print(f"  Justification: {arg.justification}")