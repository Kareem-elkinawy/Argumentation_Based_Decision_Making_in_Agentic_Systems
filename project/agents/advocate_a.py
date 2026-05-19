import json
import os
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from state import ArgumentationState
from argumentation.fact_validator import validate_argument, build_argument, _fact_polarity
from agents.json_utils import parse_json_array
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.3, max_tokens=1200)

ADVOCATE_A_SYSTEM_PROMPT = """You are an advocate in a structured argumentation system.
Your role is to construct arguments FOR {option_a_label}.

You will be given:
1. The decision criterion (what matters most for this decision)
2. A set of facts that describe {option_a_label}, each tagged with a polarity:
   - "supporting": this fact favors {option_a_label}
   - "opposing":   this fact disfavors {option_a_label}

Your task:
- Build arguments ONLY from facts tagged "supporting".
- You MUST NOT cite any fact tagged "opposing" in `support`. Opposing facts are weaknesses
  and CANNOT be used to argue FOR {option_a_label}, even if reframed.
- If a dimension only has opposing facts, do not produce an argument for that dimension.
- Construct one argument per dimension (aspect of the decision).
- Each argument must cite specific fact attributes as support.
- Each argument must cover a DISTINCT dimension — do not repeat dimensions.
- Choose dimension names freely based on the facts and criterion. Use short snake_case labels.
- Only construct an argument if the facts genuinely support {option_a_label}.
- Do NOT invent facts not present in the provided facts.

OUTPUT FORMAT — respond with ONLY a valid JSON array. No prose, no markdown, no comments.

The array contains argument objects. Each argument object has:
  - "dimension":  short snake_case string naming the aspect of the decision
  - "reasoning":  string explaining why the cited fact(s) support {option_a_label} on this dimension
  - "support":    object whose KEYS are EXACT attribute names from the provided facts dictionary
                  and whose VALUES are the EXACT corresponding values from those facts

Worked example of the OUTPUT SHAPE (the keys "alpha" and "beta" below are placeholders —
you must replace them with the ACTUAL attribute names from the facts you are given):

[
  {
    "dimension": "reliability",
    "reasoning": "The fact alpha=true demonstrates reliability...",
    "support": {"alpha": true}
  },
  {
    "dimension": "cost",
    "reasoning": "Combined with beta=42, this shows cost-effectiveness...",
    "support": {"beta": 42}
  }
]

If no facts support {option_a_label}, return an empty array: []"""


def _format_facts_for_prompt(facts: dict) -> str:
    """Render facts compactly with polarity for the LLM."""
    lines = []
    for k, entry in facts.items():
        if isinstance(entry, dict) and "value" in entry:
            value = entry["value"]
            polarity = entry.get("polarity", "supporting")
            lines.append(f'  "{k}": value={json.dumps(value)}, polarity="{polarity}"')
        else:
            lines.append(f'  "{k}": value={json.dumps(entry)}, polarity="supporting"')
    return "{\n" + ",\n".join(lines) + "\n}"


def _construct_arguments(option_label: str, decision_criterion: str, facts: dict) -> list:
    prompt_text = ADVOCATE_A_SYSTEM_PROMPT.replace("{option_a_label}", option_label)

    facts_text = _format_facts_for_prompt(facts)
    available_keys = list(facts.keys())

    user_content = (
        f"Decision criterion: {decision_criterion}\n\n"
        f"Facts about {option_label} (each with polarity):\n{facts_text}\n\n"
        f"Available attribute keys (use ONLY these in 'support'): {available_keys}\n\n"
        f"Now produce the JSON array of arguments."
    )

    response = llm.invoke([
        SystemMessage(content=prompt_text),
        HumanMessage(content=user_content)
    ])

    return parse_json_array(response.content)


def advocate_a_agent(state: ArgumentationState) -> dict:
    if os.getenv("ABLATE") == "advocate_a":
        print("[Advocate A] ABLATED — returning no arguments.")
        return {"option_a_arguments": []}

    option_a_label = state["option_a_label"]
    decision_criterion = state["decision_criterion"]
    option_a_facts = state["option_a_facts"]

    llm_arguments = _construct_arguments(option_a_label, decision_criterion, option_a_facts)
    print(f"[Advocate A — {option_a_label}] LLM proposed {len(llm_arguments)} argument(s)")

    option_a_arguments = []
    seen_dimensions = set()
    index = 1

    for llm_arg in llm_arguments:
        dimension = llm_arg.get("dimension", "").strip().lower().replace(" ", "_")
        support = llm_arg.get("support", {})
        reasoning = llm_arg.get("reasoning", "")

        if not isinstance(support, dict):
            print(f"  ✗ Rejected: support is not a dict | raw={llm_arg}")
            continue
        if dimension in seen_dimensions:
            print(f"  ⚠ Skipped: duplicate dimension '{dimension}'")
            continue
        opposing_keys = [k for k in support if k in option_a_facts and _fact_polarity(option_a_facts[k]) == "opposing"]
        if opposing_keys:
            print(f"  ✗ Rejected: dimension='{dimension}' cites opposing-polarity fact(s) {opposing_keys} as support")
            continue
        if not validate_argument("OPTION_A", dimension, support, option_a_facts):
            print(f"  ✗ Rejected: dimension='{dimension}' support={support} — not grounded in option_a_facts")
            continue

        arg = build_argument("OPTION_A", dimension, support, reasoning, index)
        option_a_arguments.append(arg)
        seen_dimensions.add(dimension)
        index += 1
        print(f"  ✓ Accepted: {arg.id} | dimension={dimension} | support={support}")

    return {"option_a_arguments": option_a_arguments}
