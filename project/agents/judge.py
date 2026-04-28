from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from state import ArgumentationState
from argumentation.argument import Argument
from argumentation.conflict_detector import detect_conflicts
from argumentation.attack_graph import build_attack_graph, get_graph_summary
from argumentation.semantics import compute_accepted_arguments
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model="llama-3.1-8b-instant", max_tokens=600)


# ─────────────────────────────────────────────
# SYSTEM PROMPT — GENERALIZED
# ─────────────────────────────────────────────

JUDGE_SYSTEM_PROMPT = """You are a judge in a structured argumentation system.
You will be given the outcome of a formal argumentation process:
- The accepted arguments (those that survived all attacks)
- The defeated arguments (those that were successfully attacked)
- The defeat trace (step-by-step record of how defeats occurred)
- The final verdict derived from the accepted arguments

Your role is to produce a clear, structured justification for the verdict.
The justification must:
1. State the verdict and what it means
2. Reference the key accepted argument(s) that drove the decision
3. Explain what was defeated and why

Write 3 concise sentences. Do not repeat the verdict word for word — explain it.
Do not mention implementation details or system internals."""


# ─────────────────────────────────────────────
# VERDICT DERIVATION — PURE PYTHON (no LLM)
# ─────────────────────────────────────────────

def _derive_verdict(accepted_arguments: list[Argument]) -> tuple[str, list[str]]:
    """
    Priority:
    1. Any strict DENY accepted → DENY (unconditional)
    2. DENY accepted (defeasible or exception) AND no PERMIT accepted → DENY
    3. DENY accepted AND PERMIT also accepted → CONDITIONAL (genuine conflict)
    4. Only PERMIT accepted → PERMIT
    5. Nothing accepted → CONDITIONAL (unresolved conflict)
    """
    if not accepted_arguments:
        return "CONDITIONAL", ["No arguments were conclusively accepted — conflict unresolved"]

    strict_deny = [a for a in accepted_arguments if a.rule_type == "strict" and a.claim == "DENY"]
    defeasible_deny = [a for a in accepted_arguments if a.rule_type == "defeasible" and a.claim == "DENY"]
    exception_deny = [a for a in accepted_arguments if a.rule_type == "exception" and a.claim == "DENY"]
    permit = [a for a in accepted_arguments if a.claim == "PERMIT"]
    any_deny = strict_deny + defeasible_deny + exception_deny

    if strict_deny:
        return "DENY", []
    if any_deny and not permit:
        return "DENY", [a.description for a in any_deny]
    if any_deny and permit:
        return "CONDITIONAL", [a.description for a in any_deny]
    if permit:
        return "PERMIT", []
    return "CONDITIONAL", ["Undetermined compliance state"]

# ─────────────────────────────────────────────
# LLM JUSTIFICATION
# ─────────────────────────────────────────────

def _generate_justification(verdict, accepted, defeated, trace, conditions):
    accepted_text = "\n".join([f"- {a.id} ({a.rule_type}, {a.claim}): {a.description}" for a in accepted]) or "None"
    defeated_text = "\n".join([f"- {a.id} ({a.rule_type}, {a.claim}): {a.description}" for a in defeated]) or "None"
    trace_text = "\n".join([f"- [{e['step']}] {e['argument']} → {e['result']}: {e['reason']}" for e in trace]) or "None"
    conditions_text = "\n".join(conditions) if conditions else "None"

    response = llm.invoke([
        SystemMessage(content=JUDGE_SYSTEM_PROMPT),
        HumanMessage(content=f"""Verdict: {verdict}

Accepted arguments:
{accepted_text}

Defeated arguments:
{defeated_text}

Defeat trace:
{trace_text}

Conditions (if CONDITIONAL):
{conditions_text}""")
    ])
    return response.content.strip()


# ─────────────────────────────────────────────
# AGENT FUNCTION
# ─────────────────────────────────────────────

def judge_agent(state: ArgumentationState) -> dict:
    """
    Single merged agent replacing conflict_analyzer + evaluator + decision.

    Pure Python (no LLM):
      1. Merge all argument rounds
      2. Detect attack relations
      3. Build attack graph
      4. Run ASPIC+ semantics
      5. Derive verdict deterministically

    One LLM call:
      6. Generate natural language justification
    """
    all_arguments = (
        state["permit_arguments"] +
        state["deny_arguments"] +
        state["rebuttal_arguments"] +
        state["counter_rebuttal_arguments"]
    )

    if not all_arguments:
        print("[Judge] No arguments — returning CONDITIONAL")
        return {
            "all_arguments": [], "attack_relations": [],
            "accepted_arguments": [], "defeated_arguments": [],
            "defeat_trace": [], "verdict": "CONDITIONAL",
            "justification": "No arguments were generated for this case.",
            "conditions": ["No arguments produced"],
        }

    # Step 2: Detect attacks (pure Python)
    strict_args     = [a for a in all_arguments if a.rule_type == "strict"]
    defeasible_args = [a for a in all_arguments if a.rule_type == "defeasible"]
    exception_args  = [a for a in all_arguments if a.rule_type == "exception"]
    all_rules = state.get("generated_rules", [])
    exception_rules = [r for r in all_rules if r["type"] == "exception"]
    attack_relations = detect_conflicts(strict_args, defeasible_args, exception_args, exception_rules)

    # Step 3: Build attack graph (pure Python)
    G = build_attack_graph(all_arguments, attack_relations)
    summary = get_graph_summary(G)

    # Step 4: ASPIC+ semantics (pure Python)
    accepted, defeated, trace = compute_accepted_arguments(G, all_arguments)

    # No-conflict path: all arguments unattacked → accept all
    if not attack_relations:
        accepted = all_arguments
        defeated = []

    # Step 5: Derive verdict (pure Python)
    verdict, conditions = _derive_verdict(accepted)

    print(f"[Judge] Total arguments : {summary['total_arguments']}")
    print(f"[Judge] Total attacks   : {summary['total_attacks']}")
    print(f"[Judge] Accepted        : {[a.id for a in accepted]}")
    print(f"[Judge] Defeated        : {[a.id for a in defeated]}")
    print(f"[Judge] Verdict         : {verdict}")

    # Step 6: Single LLM call — justification only
    justification = _generate_justification(verdict, accepted, defeated, trace, conditions)
    print(f"[Judge] Justification   : {justification}")

    return {
        "all_arguments": all_arguments,
        "attack_relations": attack_relations,
        "accepted_arguments": accepted,
        "defeated_arguments": defeated,
        "defeat_trace": trace,
        "verdict": verdict,
        "justification": justification,
        "conditions": conditions,
    }