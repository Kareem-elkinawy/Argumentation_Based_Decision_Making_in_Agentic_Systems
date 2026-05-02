import json
import re
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from state import ArgumentationState
from argumentation.argument import Argument, Attack
from argumentation.conflict_detector import aggregate_critic_attacks
from argumentation.attack_graph import build_attack_graph, get_graph_summary
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.1, max_tokens=1200)


# ─────────────────────────────────────────────────────────────────────────────
# LLM helpers — score arguments and attacks by criterion relevance (1-10)
# ─────────────────────────────────────────────────────────────────────────────

ARG_SCORING_SYSTEM_PROMPT = """You are a relevance scorer in an argumentation system.

You will receive a decision criterion and a list of arguments. For each argument, rate how
strongly it speaks to the decision criterion on a 1-100 INTEGER scale. Be precise and fair —
use the full range, distinguish similar arguments with different scores, and DO NOT anchor
on round numbers like 50, 70, 90 unless that is genuinely the right value.

Reference points:
  95-100 = directly and decisively addresses the criterion, no clear weakness
  80-94  = strongly addresses the criterion
  60-79  = clearly relevant, but with some limitation
  40-59  = moderately or partially relevant
  20-39  = weak / indirect connection to the criterion
  1-19   = barely relevant

You are NOT judging which side wins. You are ONLY rating each argument's relevance to the
criterion in isolation. Score arguments fairly even if you disagree with them.

Respond ONLY with this JSON, no markdown:
{
  "scores": [
    {"argument_id": "ARG_A_001", "score": 82, "rationale": "short justification"},
    {"argument_id": "ARG_B_001", "score": 64, "rationale": "short justification"}
  ]
}"""


ATTACK_SCORING_SYSTEM_PROMPT = """You are a relevance scorer in an argumentation system.

You will receive a decision criterion and a list of attacks. Each attack targets an argument
and either:
  - cites a counter-fact (rebuttal/undermining), or
  - quotes a concern from the original problem text (input_concern)

For each attack, you must produce TWO integer scores in [1, 100]:

1. "criterion_score" — how strongly this attack weakens its target WITH RESPECT TO THE
   DECISION CRITERION (assuming the attack is on-topic).

2. "target_relevance" — how directly and meaningfully this attack actually engages with
   the target argument's claim. A high score means the attack is squarely on point. A low
   score means the cited counter-fact does not really address what the target is claiming
   (e.g. attacking a "comfort" claim with a "price" counter-fact = low target relevance).

Reference points (for both scores):
  95-100 = decisive / squarely on point
  80-94  = strong / clearly on point
  60-79  = moderately strong / mostly on point
  40-59  = partial / tangentially on point
  20-39  = weak / loosely on point
  1-19   = negligible / off-topic

For "input_concern" attacks, cap criterion_score at 60 (these surface concerns but do not
provide direct counter-evidence — they should not exceed structured fact-based attacks).

Be fair, precise, and use the full range. DO NOT anchor on round numbers.

Respond ONLY with this JSON, no markdown:
{
  "scores": [
    {"attack_id": "ATK_A_001", "criterion_score": 78, "target_relevance": 88, "rationale": "short justification"}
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

    # Fallback: any unscored argument gets 0.5
    for a in arguments:
        if a.id not in scores:
            scores[a.id] = 0.5
    return scores


def _score_attacks_by_criterion(attacks: list, arguments: list, decision_criterion: str) -> dict:
    """Returns {attack_id: float in [0.0, 1.0]}.

    Final attack strength = (criterion_score/100) * (target_relevance/100).
    input_concern criterion_score is capped at 0.6 before multiplication.
    """
    if not attacks:
        return {}

    arg_lookup = {a.id: a for a in arguments}

    def _target_summary(atk) -> str:
        target = arg_lookup.get(atk.target_argument_id)
        if target is None:
            return "target=?"
        return (
            f"target={target.id} dim={target.dimension} support={target.support} "
            f"reasoning={target.reasoning[:120]}"
        )

    attacks_text = "\n".join(
        f"  - id={atk.id} | type={atk.attack_type} | {_target_summary(atk)} | "
        f"counter_support={atk.counter_support} | input_quote={atk.input_quote} | "
        f"reasoning={atk.reasoning}"
        for atk in attacks
    )
    user_content = (
        f"Decision criterion: {decision_criterion}\n\n"
        f"Attacks to score (each line shows the target's dimension and support so you can\n"
        f"judge target_relevance accurately):\n{attacks_text}"
    )

    response = llm.invoke([
        SystemMessage(content=ATTACK_SCORING_SYSTEM_PROMPT),
        HumanMessage(content=user_content),
    ])

    raw = response.content.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)

    scores: dict = {}
    try:
        parsed = json.loads(raw)
        for entry in parsed.get("scores", []):
            atk_id = entry.get("attack_id", "").strip()
            try:
                crit = max(1, min(100, int(entry.get("criterion_score", 50)))) / 100.0
            except (TypeError, ValueError):
                crit = 0.5
            try:
                rel = max(1, min(100, int(entry.get("target_relevance", 50)))) / 100.0
            except (TypeError, ValueError):
                rel = 0.5
            scores[atk_id] = (crit, rel)
    except Exception as e:
        print(f"[Judge] Failed to parse attack scores: {e}. Defaulting all to (0.5, 0.5).")
        scores = {atk.id: (0.5, 0.5) for atk in attacks}

    # Fallback for any unscored attack; cap input_concern criterion at 0.6.
    final_scores: dict = {}
    for atk in attacks:
        crit, rel = scores.get(atk.id, (0.5, 0.5))
        if atk.attack_type == "input_concern":
            crit = min(crit, 0.6)
        final_scores[atk.id] = {
            "criterion": crit,
            "target_relevance": rel,
            "strength": crit * rel,
        }

    return final_scores


# ─────────────────────────────────────────────────────────────────────────────
# Gradual scoring formula
# ─────────────────────────────────────────────────────────────────────────────

def _compute_gradual_scores(
    arguments: list,
    attacks: list,
    arg_scores: dict,
    atk_scores: dict,
) -> None:
    """
    In-place: assigns base_strength, survival_factor, status, score on each Argument
    and strength on each Attack.

    Gradual semantics formula (replaces grounded all-or-nothing defeat):
      base_strength(arg)   = arg_scores[arg.id]                                 ∈ [0, 1]
      strength(atk)        = atk_scores[atk.id]["strength"]                     ∈ [0, 1]
                           (= criterion_score × target_relevance, both in [0,1])

      For each argument with attacks targeting it:
        a = max(strength(atk) for atk in defeating_attacks)
        survival_factor(arg) = base_strength(arg) / (base_strength(arg) + a)

      For unattacked arguments:
        survival_factor(arg) = 1.0

      score(arg) = base_strength × survival_factor                              ∈ [0, 1]

    Status label (derived from survival_factor for UX/justification only):
        survival ≥ 0.60 → "accepted"
        survival ≤ 0.40 → "defeated"
        otherwise       → "undecided"
    """
    # Annotate attack strengths first
    for atk in attacks:
        s = atk_scores.get(atk.id)
        if isinstance(s, dict):
            atk.strength = s.get("strength", 0.5)
        elif isinstance(s, (int, float)):
            atk.strength = float(s)
        else:
            atk.strength = 0.5

    # Index attacks by target
    attacks_by_target: dict = {}
    for atk in attacks:
        attacks_by_target.setdefault(atk.target_argument_id, []).append(atk)

    # Annotate each argument
    for arg in arguments:
        arg.base_strength = arg_scores.get(arg.id, 0.5)
        defeating = attacks_by_target.get(arg.id, [])

        if not defeating:
            arg.survival_factor = 1.0
        else:
            max_attack = max(atk.strength for atk in defeating)
            denom = arg.base_strength + max_attack
            arg.survival_factor = (arg.base_strength / denom) if denom > 0 else 0.5

        # Derive status from survival_factor
        if arg.survival_factor >= 0.60:
            arg.status = "accepted"
        elif arg.survival_factor <= 0.40:
            arg.status = "defeated"
        else:
            arg.status = "undecided"

        arg.score = arg.base_strength * arg.survival_factor


# ─────────────────────────────────────────────────────────────────────────────
# Verdict — pure scoring, no separate LLM verdict call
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
- All standalone opposing claims (negative evidence) with their scores
- All critic attacks with their criterion score, target relevance, and final strength
- The winning option

Status terms:
  - "accepted"  = argument survived its attacks (or was unattacked)
  - "undecided" = argument was contested but neither side decisively won
  - "defeated"  = argument was successfully refuted by a stronger attack

Write exactly 3 sentences:
1. State the decision. Cite the winning side's highest-scoring argument that survived
   (status=accepted preferred; otherwise the highest-scoring undecided argument).
   DO NOT cite an argument as the rationale if it was defeated, and DO NOT praise an
   argument for "reframing" a weakness as a strength.
2. Acknowledge what the losing side had going for it: their strongest surviving argument,
   their strongest attack on the winner, OR a heavy opposing claim against the winner.
   Use plain language ("narrowly defeated", "weakened but standing", etc.) — not just "defeated".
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
            f"  [{atk.id}] type={atk.attack_type} | target={atk.target_argument_id} "
            f"| strength={atk.strength:.2f} | {atk.reasoning}"
            for atk in atks
        )

    def _opp_lines(opps):
        if not opps:
            return "Opposing claims (negative evidence): none"
        return "Opposing claims (negative evidence):\n" + "\n".join(
            f"  [{o.id}] against={o.claim} | dimension={o.dimension} "
            f"| base={o.base_strength:.2f} | penalty={abs(o.score):.2f} | {o.reasoning}"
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
            f"for {losing_label}. The gradual semantics weighs each argument by criterion relevance "
            f"and reduces scores for arguments defeated by critic attacks."
        )


# ─────────────────────────────────────────────────────────────────────────────
# Main agent
# ─────────────────────────────────────────────────────────────────────────────

def judge_agent(state: ArgumentationState) -> dict:
    """
    Pipeline:
      1. Aggregate critic attacks → attack_relations + synthetic attack nodes
      2. Build attack graph
      3. Run grounded semantics → assigns status to each argument
      4. LLM call: score every argument's criterion relevance (0.0-1.0)
      5. LLM call: score every attack's criterion relevance (0.0-1.0)
      6. Compute gradual scores on arguments
      7. Sum scores per option → winner = higher total
      8. LLM call: produce 3-sentence justification
    """
    option_a_label = state["option_a_label"]
    option_b_label = state["option_b_label"]
    decision_criterion = state["decision_criterion"]

    arguments_a = state.get("option_a_arguments", [])
    arguments_b = state.get("option_b_arguments", [])
    all_arguments = arguments_a + arguments_b

    all_attacks = (
        state.get("critic_a_attacks", []) +
        state.get("critic_b_attacks", [])
    )

    # Opposing claims: argument_role="opposing", scored negatively
    # OPP_B_XXX has claim="OPTION_B" → negative against B
    # OPP_A_XXX has claim="OPTION_A" → negative against A
    all_opposing_claims = state.get("opposing_claims", [])

    # ── No arguments at all → only legitimate UNDECIDED case
    if not all_arguments and not all_opposing_claims:
        print("[Judge] No arguments produced — UNDECIDED")
        return {
            "all_arguments": [],
            "all_attacks": [],
            "attack_relations": [],
            "accepted_arguments": [],
            "defeated_arguments": [],
            "defeat_trace": [],
            "decision": "UNDECIDED",
            "decision_label": None,
            "justification": "No arguments were generated for either option — the extractor could not identify any structured facts from the input text.",
            "all_opposing_claims": [],
        }

    # ── Step 1-2: Build attack graph (kept for traceability, not for status)
    attack_relations, synthetic_nodes = aggregate_critic_attacks(
        all_arguments, state.get("critic_a_attacks", []), state.get("critic_b_attacks", [])
    )
    G = build_attack_graph(all_arguments, attack_relations, synthetic_nodes)
    summary = get_graph_summary(G)

    print(f"[Judge] Total arguments    : {summary['total_arguments']}")
    print(f"[Judge] Total attack nodes : {summary['total_attack_nodes']}")
    print(f"[Judge] Total attack edges : {summary['total_attacks']}")
    if all_opposing_claims:
        print(f"[Judge] Opposing claims    : {[o.id for o in all_opposing_claims]}")

    # ── Step 3: LLM scoring (constructive arguments)
    print(f"[Judge] Scoring {len(all_arguments)} constructive argument(s) by criterion relevance...")
    arg_scores = _score_arguments_by_criterion(all_arguments, decision_criterion)

    # Score opposing claims separately — same prompt, same scale
    if all_opposing_claims:
        print(f"[Judge] Scoring {len(all_opposing_claims)} opposing claim(s) by criterion relevance...")
        opp_scores = _score_arguments_by_criterion(all_opposing_claims, decision_criterion)
    else:
        opp_scores = {}

    if all_attacks:
        print(f"[Judge] Scoring {len(all_attacks)} attack(s) by criterion relevance × target relevance...")
        atk_scores = _score_attacks_by_criterion(all_attacks, all_arguments, decision_criterion)
    else:
        atk_scores = {}

    # ── Step 4: Compute gradual scores (status is derived from survival_factor)
    _compute_gradual_scores(all_arguments, all_attacks, arg_scores, atk_scores)
    accepted = [a for a in all_arguments if a.status == "accepted"]
    defeated = [a for a in all_arguments if a.status == "defeated"]
    undecided = [a for a in all_arguments if a.status == "undecided"]
    trace = [{"step": "gradual_semantics", "accepted": [a.id for a in accepted],
              "defeated": [a.id for a in defeated], "undecided": [a.id for a in undecided]}]
    print(f"[Judge] Accepted           : {[a.id for a in accepted]}")
    print(f"[Judge] Undecided          : {[a.id for a in undecided]}")
    print(f"[Judge] Defeated           : {[a.id for a in defeated]}")

    # Opposing claims: accepted by default (no attacks target them), score = -base
    for opp in all_opposing_claims:
        opp.status = "accepted"
        opp.base_strength = opp_scores.get(opp.id, 0.5)
        opp.survival_factor = 1.0
        opp.score = -(opp.base_strength * opp.survival_factor)  # negative contribution

    # Print per-argument breakdown
    print(f"[Judge] ── Argument breakdown ──")
    for arg in all_arguments:
        print(
            f"  [{arg.id}] side={arg.claim} status={arg.status:<9} "
            f"base={arg.base_strength:.2f} survival={arg.survival_factor:.2f} "
            f"score={arg.score:.2f} (display={round(arg.score * 100)})"
        )

    if all_attacks:
        print(f"[Judge] ── Attack breakdown ──")
        for atk in all_attacks:
            s = atk_scores.get(atk.id, {})
            crit = s.get("criterion", atk.strength) if isinstance(s, dict) else atk.strength
            rel = s.get("target_relevance", 1.0) if isinstance(s, dict) else 1.0
            print(
                f"  [{atk.id}] {atk.attack_type:<14} target={atk.target_argument_id} "
                f"crit={crit:.2f} rel={rel:.2f} strength={atk.strength:.2f} "
                f"(display={round(atk.strength * 100)})"
            )

    if all_opposing_claims:
        print(f"[Judge] ── Opposing claims breakdown ──")
        for opp in all_opposing_claims:
            print(
                f"  [{opp.id}] claim={opp.claim} dimension={opp.dimension} "
                f"base={opp.base_strength:.2f} score={opp.score:.2f} (penalty={round(abs(opp.score) * 100)})"
            )

    # ── Step 7: Sum scores per option
    # Constructive arguments contribute positively
    # Opposing claims contribute negatively to their own claim's option
    # OPP_A_XXX has claim=OPTION_A → penalty on A
    # OPP_B_XXX has claim=OPTION_B → penalty on B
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
        # True tie — break by argument count, then default to A
        if len(arguments_a) >= len(arguments_b):
            winner = "OPTION_A"
            winner_label = option_a_label
        else:
            winner = "OPTION_B"
            winner_label = option_b_label
        print(f"[Judge] Tied scores — broke tie via argument count → {winner}")

    # ── Step 8: Justification
    justification = _build_justification(
        arguments_a, arguments_b, all_attacks, all_opposing_claims,
        option_a_label, option_b_label, decision_criterion,
        total_a, total_b, winner,
    )

    print(f"[Judge] Decision           : {winner} ({winner_label})")
    print(f"[Judge] Justification      : {justification}")

    return {
        "all_arguments": all_arguments,
        "all_attacks": all_attacks,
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
