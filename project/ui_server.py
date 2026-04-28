import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from main import run_from_text

app = Flask(__name__, static_folder="ui_static")
CORS(app)


@app.route("/")
def index():
    return send_from_directory("ui_static", "index.html")


@app.route("/api/run", methods=["POST"])
def run():
    data = request.get_json()
    text = data.get("text", "").strip()
    if not text:
        return jsonify({"error": "No input text provided"}), 400

    try:
        result = run_from_text(text)

        rules = result.get("generated_rules", [])
        profile = result.get("generated_profile", {})
        accepted = [a.id for a in result.get("accepted_arguments", [])]
        defeated = [a.id for a in result.get("defeated_arguments", [])]

        all_args = result.get("all_arguments", [])
        args_detail = [
            {
                "id": a.id,
                "claim": a.claim,
                "rule_type": a.rule_type,
                "scope": a.scope,
                "description": a.description,
                "accepted": a.id in accepted,
            }
            for a in all_args
        ]

        return jsonify({
            "system_id": result.get("system_id", "SYS_001"),
            "verdict": result.get("verdict"),
            "justification": result.get("justification"),
            "conditions": result.get("conditions", []),
            "rules": rules,
            "profile": profile,
            "accepted_arguments": accepted,
            "defeated_arguments": defeated,
            "arguments": args_detail,
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("Starting UI server at http://localhost:5000")
    app.run(debug=False, port=5000)