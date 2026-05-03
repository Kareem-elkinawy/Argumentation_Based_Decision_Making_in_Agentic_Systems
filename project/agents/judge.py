import json
import re
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from state import ArgumentationState
from argumentation.argument import Argument, Attack
from argumentation.conflict_detector import build_attacks
from argumentation.attack_graph import build_attack_graph, get_graph_summary
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.1, max_tokens=1500)


# ─────────────────────────────────────────────────────────────────────────────
# LLM helpers — score arguments / opposing claims by criterion relevance (1-100)
# ─────────────────────────────────────────────────────────────────────────────

ARG_SCORING_SYSTEM_PROMPT = """You are a strict, impartial relevance scorer in an argumentation system.

You will receive a decision criterion and a list of arguments (each grounded in a specific
fact). For each argument, rate how DIRECTLY the cited FACT speaks to the decision criterion
on a 1-100 INTEGER scale.

CRITICAL RULES:
- Score the FACT'S relevance to the criterion. Do NOT be persuaded by the argument's
  reasoning text — reasoning may be advocacy-flavored and stretch tenuous connections.
- If the cited fact is on a DIFFERENT dimension than the criterion, score BELOW 30.
  Do not search for indirect connections.
- Use the FULL range. Distinguish similar arguments with different scores.
- DO NOT anchor on round numbers (50, 70, 90) unless that is genuinely the right value.
- Be fair across both sides. Score arguments you disagree with on their actual merit.

Reference points:
  95-100 = the fact directly and decisively addresses the criterion
  80-94  = the fact strongly addresses the criterion
  60-79  = clearly relevant, with some limitation
  40-59  = partial / qualified relevance
  20-39  = weak / indirect connection only
   1-19  = barely relevant or off-topic

Worked examples (criterion = "long-term driving comfort"):
  - fact "interior=best"        → ~95 (interior IS comfort)
  - fact "reliability=high"     → ~55 (less breakdown discomfort, indirect)
  - fact "running_cost=lower"   → ~15 (cost is a different dimension; do NOT rationalize)
  - fact "speed=faster"         → ~20 (speed isn't comfort)

Respond ONLY with this JSON, no markdown:
{
  "scores": [
    {"argument_id": "ARG_A_001", "score": 17, "rationale": "short justification"},
    {"argument_id": "ARG_B_001", "score": 92, "rationale": "short justification"}
  ]
}"""


def _score_arguments_by_criterion(arguments: list, decision_criterion: str) -> dict:
    """Returns {argument_id: float in [0.0, 1.0]}."""
    if not arguments:
        return {}

    args_text = "\n".join(
        f"  - id={a.id} | side={a.claim} | dimension={a.dimension} | "
        f"support={a.support} | reasoning={a.reasoning}"
        for a in arguments
    )
    user_content = (
        f"Decision criterion: {decision_criterion}\n\n"
        f"Arguments to score:\n{args_text}"
    )

    response = llm.invoke([
        SystemMessage(content=ARG_SCORING_SYSTEM_PROMPT),
        HumanMessage(content=user_content),
    ])

    raw = response.content.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)

    scores: dict = {}
    try:
        parsed = json.loads(raw)
        for entry in parsed.get("scores", []):
            arg_id = entry.get("argument_id", "").strip()
            raw_score = entry.get("score", 50)
            try:
                normalized = max(1, min(100, int(raw_score))) / 100.0
            except (TypeError, ValueError):
                normalized = 0.5
            scores[arg_id] = normalized
    except Exception as e:
        print(f"[Judge] Failed to parse argument scores: {e}. Defaulting all to 0.5.")
        scores = {a.id: 0.5 for a in arguments}

    for a in arguments:
        if a.id not in scores:
            scores[a.id] = 0.5
    return scores


# ─────────────────────────────────────────────────────────────────────────────
# Gradual scoring — survival = base / (base + max_attack); status from survival
# ─────────────────────────────────────────────────────────────────────────────

def _compute_gradual_scores(constructive_arguments: list, attacks: list) -> None:
    """In-place: assigns survival_factor, status, score on each constructive Argument."""
    attacks_by_target: dict = {}
    for atk in attacks:
        attacks_by_target.setdefault(atk.target_argument_id, []).append(atk)

    for arg in constructive_arguments:
        defeating = attacks_by_target.get(arg.id, [])
        if not defeating:
            arg.survival_factor = 1.0
        else:
            max_attack = max(atk.strength for atk in defeating)
            denom = arg.base_strength + max_attack
            arg.survival_factor = (arg.base_strength / denom) if denom > 0 else 0.5

        if arg.survival_factor >= 0.60:
            arg.status = "accepted"
        elif arg.survival_factor <= 0.40:
            arg.status = "defeated"
        else:
            arg.status = "undecided"

        arg.score = arg.base_strength * arg.survival_factor


# ─────────────────────────────────────────────────────────────────────────────
# Justification (LLM)
# ─────────────────────────────────────────────────────────────────────────────

def _build_justification(
    arguments_a: list,
    arguments_b: list,
    attacks: list,
    opposing_claims: list,
    option_a_label: str,
    option_b_label: str,
    decision_criterion: str,
    total_a: float,
    total_b: float,
    winner: str,
) -> str:
    """LLM produces a 3-sentence justification given the full picture."""
    sys_prompt = """You write the final justification for an argumentation-based decision.

You are given:
- The decision criterion
- Both options' constructive arguments with their gradual scores
  (status, base_strength, survival_factor, score)
- All standalone opposing claims (negative evidence) with their criterion-relevance
- All attacks with their type (preference / self_weakness) and strength
- The winning option

Status terms (derived from survival_factor; do not invent others):
  - "accepted"  = argument survived its attacks (or was unattacked)
  - "undecided" = argument was contested, neither side decisively won
  - "defeated"  = argument was successfully refuted by a stronger attacker

Write exactly 3 sentences:
1. State the decision. Cite the winning side's highest-scoring SURVIVING argument
   (status=accepted preferred; otherwise highest-scoring undecided).
   DO NOT cite a defeated argument as the rationale.
   DO NOT praise an argument for "reframing" a weakness as a strength.
2. Acknowledge what the losing side had going for it: their strongest surviving argument,
   their strongest attack on the winner, OR a heavy opposing claim against the winner.
   Use plain language ("narrowly defeated", "weakened but standing", etc.).
3. State the score totals and what the gap means in one sentence.

Respond with ONLY the 3-sentence justification text. No preamble, no JSON, no markdown."""

    def _arg_lines(args, label):
        if not args:
            return f"{label}: none"
        return f"{label}:\n" + "\n".join(
            f"  [{a.id}] {a.dimension} | status={a.status} | base={a.base_strength:.2f} "
            f"| survival={a.survival_factor:.2f} | score={a.score:.2f} | {a.reasoning}"
            for a in args
        )

    def _atk_lines(atks):
        if not atks:
            return "Attacks: none"
        return "Attacks:\n" + "\n".join(
            f"  [{atk.id}] type={atk.attack_type} | {atk.attacker_id} → {atk.target_argument_id} "
            f"| strength={atk.strength:.2f} | {atk.label}"
            for atk in atks
        )

    def _opp_lines(opps):
        if not opps:
            return "Opposing claims (negative evidence): none"
        return "Opposing claims (negative evidence):\n" + "\n".join(
            f"  [{o.id}] against={o.claim} | dimension={o.dimension} "
            f"| relevance={o.base_strength:.2f} | {o.reasoning}"
            for o in opps
        )

    user_content = (
        f"Decision criterion: {decision_criterion}\n\n"
        f"Option A: {option_a_label}    total score: {total_a:.2f}\n"
        f"Option B: {option_b_label}    total score: {total_b:.2f}\n"
        f"Winner: {winner}\n\n"
        f"{_arg_lines(arguments_a, f'Option A ({option_a_label}) arguments')}\n\n"
        f"{_arg_lines(arguments_b, f'Option B ({option_b_label}) arguments')}\n\n"
        f"{_atk_lines(attacks)}\n\n"
        f"{_opp_lines(opposing_claims)}"
    )

    try:
        response = llm.invoke([
            SystemMessage(content=sys_prompt),
            HumanMessage(content=user_content),
        ])
        return response.content.strip()
    except Exception as e:
        print(f"[Judge] Justification LLM failed: {e}. Using fallback.")
        winning_label = option_a_label if winner == "OPTION_A" else option_b_label
        losing_label = option_b_label if winner == "OPTION_A" else option_a_label
        return (
            f"{winning_label} prevails on the criterion '{decision_criterion}' with a total "
            f"argument score of {max(total_a, total_b):.2f}, compared to {min(total_a, total_b):.2f} "
            f"for {losing_label}. Attacks are derived from criterion relevance and same-side weaknesses."
        )


# ─────────────────────────────────────────────────────────────────────────────
# Main agent
# ─────────────────────────────────────────────────────────────────────────────

def judge_agent(state: ArgumentationState) -> dict:
    """
    Pipeline:
      1. Score every constructive argument and opposing claim by criterion relevance.
      2. Build the attack graph deterministically:
         - cross-side preference edges between constructive arguments
         - self-weakness edges from opposing claims onto same-side constructive args
      3. Compute survival_factor and score for each constructive argument.
      4. Sum scores per side → winner.
      5. LLM produces a 3-sentence justification.
    """
    option_a_label = state["option_a_label"]
    option_b_label = state["option_b_label"]
    decision_criterion = state["decision_criterion"]

    arguments_a = state.get("option_a_arguments", [])
    arguments_b = state.get("option_b_arguments", [])
    all_arguments = arguments_a + arguments_b
    all_opposing_claims = state.get("opposing_claims", [])

    # No content at all → UNDECIDED
    if not all_arguments and not all_opposing_claims:
        print("[Judge] No arguments produced — UNDECIDED")
        return {
            "all_arguments": [],
            "all_attacks": [],
            "all_opposing_claims": [],
            "attack_relations": [],
            "accepted_arguments": [],
            "defeated_arguments": [],
            "defeat_trace": [],
            "decision": "UNDECIDED",
            "decision_label": None,
            "justification": "No arguments were generated for either option — the extractor could not identify any structured facts from the input text.",
        }

    # ── Step 1: LLM relevance scoring ────────────────────────────────────────
    print(f"[Judge] Scoring {len(all_arguments)} constructive argument(s) by criterion relevance...")
    arg_relevance = _score_arguments_by_criterion(all_arguments, decision_criterion)
    for arg in all_arguments:
        arg.base_strength = arg_relevance.get(arg.id, 0.5)

    if all_opposing_claims:
        print(f"[Judge] Scoring {len(all_opposing_claims)} opposing claim(s) by criterion relevance...")
        opp_relevance = _score_arguments_by_criterion(all_opposing_claims, decision_criterion)
    else:
        opp_relevance = {}
    for opp in all_opposing_claims:
        opp.base_strength = opp_relevance.get(opp.id, 0.5)

    # ── Step 2: Build attack graph (deterministic, no LLM) ───────────────────
    attacks, attack_relations = build_attacks(
        all_arguments, all_opposing_claims,
        arg_relevance, opp_relevance, decision_criterion,
    )

    # NetworkX graph for traceability — nodes include both constructive args AND opposing claims
    all_nodes = all_arguments + all_opposing_claims
    G = build_attack_graph(all_nodes, attack_relations, synthetic_attack_nodes=None)
    summary = get_graph_summary(G)
    print(f"[Judge] Total nodes        : {summary['total_arguments']}")
    print(f"[Judge] Total attack edges : {summary['total_attacks']}")

    # ── Step 3: Compute survival/score per constructive argument ─────────────
    _compute_gradual_scores(all_arguments, attacks)
    accepted = [a for a in all_arguments if a.status == "accepted"]
    undecided = [a for a in all_arguments if a.status == "undecided"]
    defeated = [a for a in all_arguments if a.status == "defeated"]
    print(f"[Judge] Accepted           : {[a.id for a in accepted]}")
    print(f"[Judge] Undecided          : {[a.id for a in undecided]}")
    print(f"[Judge] Defeated           : {[a.id for a in defeated]}")

    # Opposing claims are standalone negative evidence (not in the attack graph as edges).
    # They contribute negatively to their target side's total: score = -(relevance × 1.0).
    for opp in all_opposing_claims:
        opp.status = "accepted"
        opp.survival_factor = 1.0
        opp.score = -(opp.base_strength * opp.survival_factor)

    # ── Argument breakdown ────────────────────────────────────────────────────
    print(f"[Judge] ── Argument breakdown ──")
    for arg in all_arguments:
        print(
            f"  [{arg.id}] side={arg.claim} status={arg.status:<9} "
            f"base={arg.base_strength:.2f} survival={arg.survival_factor:.2f} "
            f"score={arg.score:.2f} (display={round(arg.score * 100)})"
        )

    if attacks:
        print(f"[Judge] ── Attack breakdown ──")
        for atk in attacks:
            print(
                f"  [{atk.id}] {atk.attack_type:<14} {atk.attacker_id} → {atk.target_argument_id} "
                f"strength={atk.strength:.2f} (display={round(atk.strength * 100)})"
            )

    if all_opposing_claims:
        print(f"[Judge] ── Opposing claims breakdown ──")
        for opp in all_opposing_claims:
            print(
                f"  [{opp.id}] against={opp.claim} dimension={opp.dimension} "
                f"relevance={opp.base_strength:.2f} score={opp.score:.2f} "
                f"(penalty={round(abs(opp.score) * 100)})"
            )

    # ── Step 4: Sum totals per side ──────────────────────────────────────────
    # Constructive args contribute positively; opposing claims contribute negatively
    # to whichever side they are AGAINST.
    opp_a = [o for o in all_opposing_claims if o.claim == "OPTION_A"]
    opp_b = [o for o in all_opposing_claims if o.claim == "OPTION_B"]
    total_a = sum(a.score for a in arguments_a) + sum(o.score for o in opp_a)
    total_b = sum(a.score for a in arguments_b) + sum(o.score for o in opp_b)
    print(f"[Judge] Option A total: {total_a:.2f} (display={round(total_a * 100)})")
    print(f"[Judge] Option B total: {total_b:.2f} (display={round(total_b * 100)})")

    if total_a > total_b:
        winner = "OPTION_A"
        winner_label = option_a_label
    elif total_b > total_a:
        winner = "OPTION_B"
        winner_label = option_b_label
    else:
        if len(arguments_a) >= len(arguments_b):
            winner = "OPTION_A"
            winner_label = option_a_label
        else:
            winner = "OPTION_B"
            winner_label = option_b_label
        print(f"[Judge] Tied scores — broke tie via argument count → {winner}")

    # ── Step 5: Justification ────────────────────────────────────────────────
    justification = _build_justification(
        arguments_a, arguments_b, attacks, all_opposing_claims,
        option_a_label, option_b_label, decision_criterion,
        total_a, total_b, winner,
    )

    print(f"[Judge] Decision           : {winner} ({winner_label})")
    print(f"[Judge] Justification      : {justification}")

    trace = [{
        "step": "gradual_semantics_with_derived_attacks",
        "accepted": [a.id for a in accepted],
        "undecided": [a.id for a in undecided],
        "defeated": [a.id for a in defeated],
    }]

    return {
        "all_arguments": all_arguments,
        "all_attacks": attacks,
        "all_opposing_claims": all_opposing_claims,
        "attack_relations": attack_relations,
        "accepted_arguments": accepted,
        "defeated_arguments": defeated,
        "defeat_trace": trace,
        "decision": winner,
        "decision_label": winner_label,
        "justification": justification,
        "option_a_total_score": total_a,
        "option_b_total_score": total_b,
    }