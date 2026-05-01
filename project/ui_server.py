import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from main import run

app = Flask(__name__, static_folder="ui_static")
CORS(app)


@app.route("/")
def index():
    return send_from_directory("ui_static", "index.html")


@app.route("/api/run", methods=["POST"])
def run_api():
    data = request.get_json()
    text = data.get("text", "").strip()
    if not text:
        return jsonify({"error": "No input text provided"}), 400

    try:
        result = run(text)

        accepted_ids = {a.id for a in result.get("accepted_arguments", [])}
        defeated_ids = {a.id for a in result.get("defeated_arguments", [])}

        all_args = result.get("all_arguments", [])
        args_detail = [
            {
                "id": a.id,
                "claim": a.claim,
                "dimension": a.dimension,
                "support": a.support,
                "reasoning": a.reasoning,
                "status": a.status,
                "base_strength": round(a.base_strength, 3),
                "survival_factor": round(a.survival_factor, 3),
                "score": round(a.score, 3),
                "score_display": round(a.score * 100),
                "base_strength_display": round(a.base_strength * 100),
            }
            for a in all_args
        ]

        all_attacks = result.get("all_attacks", [])
        attacks_detail = [
            {
                "id": atk.id,
                "attacker": atk.attacker,
                "target_argument_id": atk.target_argument_id,
                "attack_type": atk.attack_type,
                "counter_support": atk.counter_support,
                "input_quote": atk.input_quote,
                "reasoning": atk.reasoning,
                "strength": round(atk.strength, 3),
                "strength_display": round(atk.strength * 100),
            }
            for atk in all_attacks
        ]

        all_opposing = result.get("all_opposing_claims", [])
        opposing_detail = [
            {
                "id": o.id,
                "claim": o.claim,
                "dimension": o.dimension,
                "support": o.support,
                "reasoning": o.reasoning,
                "argument_role": o.argument_role,
                "base_strength": round(o.base_strength, 3),
                "score": round(o.score, 3),
                "score_display": round(abs(o.score) * 100),
                "base_strength_display": round(o.base_strength * 100),
            }
            for o in all_opposing
        ]

        attack_relations = [
            {"from": att, "to": tgt}
            for att, tgt in result.get("attack_relations", [])
        ]

        total_a = result.get("option_a_total_score") or 0.0
        total_b = result.get("option_b_total_score") or 0.0

        return jsonify({
            "case_id": result.get("case_id", "CASE_001"),
            "option_a_label": result.get("option_a_label"),
            "option_b_label": result.get("option_b_label"),
            "decision_criterion": result.get("decision_criterion"),
            "option_a_facts": result.get("option_a_facts", {}),
            "option_b_facts": result.get("option_b_facts", {}),
            "decision": result.get("decision"),
            "decision_label": result.get("decision_label"),
            "justification": result.get("justification"),
            "option_a_total_score": round(total_a, 3),
            "option_b_total_score": round(total_b, 3),
            "option_a_total_display": round(total_a * 100),
            "option_b_total_display": round(total_b * 100),
            "accepted_arguments": list(accepted_ids),
            "defeated_arguments": list(defeated_ids),
            "arguments": args_detail,
            "attacks": attacks_detail,
            "opposing_claims": opposing_detail,
            "attack_relations": attack_relations,
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("Starting UI server at http://localhost:5000")
    app.run(debug=False, port=5000)
