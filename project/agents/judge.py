import json
import os
import re
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from state import ArgumentationState
from argumentation.argument import Argument, Attack
from argumentation.conflict_detector import build_attacks
from argumentation.attack_graph import build_attack_graph, get_graph_summary
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.0, max_tokens=1500)


# ─────────────────────────────────────────────────────────────────────────────
# LLM helpers — score arguments / opposing claims by criterion relevance (1-100)
# ─────────────────────────────────────────────────────────────────────────────

ARG_SCORING_SYSTEM_PROMPT = """You are a fair, careful relevance scorer in an argumentation system.

For each argument, rate how strongly it speaks to the decision criterion on a 1-100
INTEGER scale.

The score reflects how strongly the cited FACT bears on the criterion — whether
directly, or through a reasonable practical chain of cause and effect. The argument's
REASONING serves as evidence for that chain: sound, non-stretched reasoning supports
a higher score; contrived or speculative reasoning lowers it.

BE FAIR. A fact that isn't a literal match for the criterion phrase can still
genuinely bear on the criterion through a clear and short practical chain. Recognize
these real connections. Do NOT dismiss a fact as off-topic just because it isn't a
direct match.

BE SKEPTICAL. If the connection requires multiple speculative steps, or feels
contrived, or only holds under unusual interpretations, do not reward it. The
reasoning should be persuasive to a thoughtful reader, not just to the side
advocating it.

Score weighting: roughly 60% the strength of the fact's bearing on the criterion
(direct or via short reasonable chain), 40% the soundness of the reasoning that
explains the chain.

Reference bands:
  95-100 = directly and decisively addresses the criterion
  80-94  = strongly addresses, with a short and obvious connection
  60-79  = meaningfully relevant; real but indirect via a reasonable chain
  40-59  = some relevance, requires a few inferential steps but plausible
  20-39  = weak — only via speculative or stretched reasoning
   1-19  = essentially off-topic or nonsensical for the criterion

RULES:
- Use the FULL range. Distinguish similar arguments with different scores.
- Do NOT anchor on round numbers (50, 70, 90) unless genuinely correct.
- Be fair across both sides. Score on merit, not on which side argues it.

CRITICAL — RELEVANCE IS NOT VALUE:
The score measures HOW DIRECTLY the argument's dimension addresses the criterion. It does
NOT measure whether the cited value is favorable or unfavorable for the side arguing it.
Whether a cited number is "good" or "bad" for that side is handled separately by the
scoring pipeline and must NOT be reflected in this relevance score.

If two arguments cite the SAME TYPE of fact about the criterion targeting the same
criterion, they should receive SIMILAR scores — the relevance of the DIMENSION is
identical even when the cited VALUES are very different. Giving wildly different
relevance scores to two arguments that both directly cite the criterion's measurable
dimension is an error. Re-check before submitting.

Respond ONLY with JSON in this exact shape, no markdown:
{
  "scores": [
    {"argument_id": "<id>", "score": <integer 1-100>, "rationale": "<short justification>"}
  ]
}
Include one entry per argument provided."""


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

        # Binary status: defeated (< 0.30) means score = 0; otherwise accepted.
        # Args with base_strength >= 0.43 cannot be defeated by any attack <= 1.0.
        if arg.survival_factor >= 0.30:
            arg.status = "accepted"
            arg.score = arg.base_strength * arg.survival_factor
        else:
            arg.status = "defeated"
            arg.score = 0.0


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
    """LLM produces a natural-language recommendation, written for someone outside the system."""
    sys_prompt = """You write the final recommendation for a decision the user just submitted.
Write it the way a thoughtful colleague would summarize the case in plain English.
The reader has NOT used this system before — they will not understand internal references
like "ARG_B_002" or numerical scores. DO NOT include any of those in your output.

You have access to (use it implicitly, do not quote it):
- The decision criterion in plain words.
- The two options with their human-readable labels.
- Each argument's dimension (e.g. "comfort", "cost-effectiveness"), whether it survived,
  was contested, or was defeated, and the underlying fact it relies on.
- Each side's acknowledged weaknesses (opposing claims) and what dimensions they touch.
- The winning option.

Write 2 to 4 sentences. Use the option NAMES (the human labels), not "Option A" or
"OPTION_A". Refer to arguments by their DIMENSION and the underlying fact in plain
language (for example: "the comfort case, anchored in the better interior"), not by id.
Do not mention numeric scores, percentages, or relevance values.

Cover, in this order:
  1. The recommendation and the single strongest reason for it — the winning side's
     strongest surviving point, in plain language.
  2. What the other side had going for it — their strongest counter-point, OR a notable
     weakness of the winner — phrased fairly, without dismissing it.
  3. (Optional, only if helpful) one sentence saying in plain words how close or
     decisive the call is ("a clear win", "a close call", "narrow margin").

Tone: confident but balanced. No hedging. No emojis. No headings. No bullet points.
Just plain prose."""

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
    # Ablation: bypass all judge computation — no relevance scoring, no attack graph,
    # no gradual semantics, no justification. Returns UNDECIDED on every case → 0% accuracy.
    if os.getenv("ABLATE") == "judge":
        print("[Judge] ABLATED - no argumentation framework, returning UNDECIDED.")
        a_args = state.get("option_a_arguments", []) or []
        b_args = state.get("option_b_arguments", []) or []
        opposing = state.get("opposing_claims", []) or []
        return {
            "all_arguments": a_args + b_args,
            "all_attacks": [],
            "all_opposing_claims": opposing,
            "attack_relations": [],
            "accepted_arguments": [],
            "defeated_arguments": [],
            "defeat_trace": [{"step": "ablated_judge_no_computation"}],
            "decision": "UNDECIDED",
            "decision_label": None,
            "justification": "[ablation:judge] No argumentation framework — decision suppressed.",
            "option_a_total_score": 0.0,
            "option_b_total_score": 0.0,
        }
    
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
    defeated = [a for a in all_arguments if a.status == "defeated"]
    print(f"[Judge] Accepted           : {[a.id for a in accepted]}")
    print(f"[Judge] Defeated           : {[a.id for a in defeated]}")

    # Opposing claims are now attackers in the graph (each targets the flagship of its
    # target side). Their entire effect flows through that edge. They do NOT contribute
    # directly to side totals.
    for opp in all_opposing_claims:
        opp.status = "accepted"
        opp.survival_factor = 1.0
        opp.score = 0.0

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
                f"relevance={opp.base_strength:.2f} (display={round(opp.base_strength * 100)})"
            )

    # ── Step 4: Sum totals per side ──────────────────────────────────────────
    # Side total = sum of constructive arg scores. Opposing claims affect this
    # via the self_weakness edges they produce (already reflected in arg.score).
    total_a = sum(a.score for a in arguments_a)
    total_b = sum(a.score for a in arguments_b)
    print(f"[Judge] Option A total: {total_a:.2f} (display={round(total_a * 100)})")
    print(f"[Judge] Option B total: {total_b:.2f} (display={round(total_b * 100)})")

    if total_a > total_b:
        winner = "OPTION_A"
        winner_label = option_a_label
    elif total_b > total_a:
        winner = "OPTION_B"
        winner_label = option_b_label
    elif total_a == 0 and total_b == 0:
        # Both sides have no surviving arguments — no defensible decision can be made.
        winner = "UNDECIDED"
        winner_label = None
        print("[Judge] No surviving arguments on either side — UNDECIDED")
    else:
        # Non-zero tie — fall back to argument count
        if len(arguments_a) >= len(arguments_b):
            winner = "OPTION_A"
            winner_label = option_a_label
        else:
            winner = "OPTION_B"
            winner_label = option_b_label
        print(f"[Judge] Tied scores — broke tie via argument count → {winner}")

    # ── Step 5: Justification ────────────────────────────────────────────────
    if winner == "UNDECIDED":
        justification = (
            "No defensible recommendation can be made: every constructive argument on "
            "both sides was defeated by attacks, leaving no surviving evidence to "
            "ground a decision on the stated criterion."
        )
    else:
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