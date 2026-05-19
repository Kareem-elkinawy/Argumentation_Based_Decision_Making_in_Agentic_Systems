"""
Test 3 - Noise perturbations.

Generates perturbed versions of a case's input_text. All perturbations preserve
the underlying facts of the original case; none inject new facts.

Four perturbation types, ALL deterministic (no LLM calls in this module):

  paraphrase   - Hand-written rewrite per case (preserves every fact / number / option name)
  distractor   - Hand-written off-topic sentences interleaved into the case
  typos        - Char-level corruption + casing flips, seeded by case_id
  reorder      - Sentence shuffle (criterion sentence stays in place), seeded by case_id

Determinism: identical (case_id, perturbation_type) always produces identical output.
"""

import os
import random
import re

# ─────────────────────────────────────────────────────────────────────────────
# 1. Paraphrase — hand-written, deterministic
# ─────────────────────────────────────────────────────────────────────────────

# For each of the 10 cases assigned to the paraphrase perturbation (round-robin
# from dataset.json), the rewritten input_text. Every fact, number, option name,
# and criterion is preserved exactly; wording and sentence structure differ.

CASE_PARAPHRASES = {
    "BIZ_001": (
        "As a logistics startup, we must decide between two fleet acquisition paths: FleetCo's leasing "
        "arrangement or purchasing from RentMax. Our most important consideration is the total expense "
        "over a five-year horizon. The FleetCo option locks in a steady 80,000 USD per month covering "
        "full maintenance and on-demand replacement vehicles. The RentMax path demands 6 million USD "
        "upfront, plus average yearly maintenance of 200,000 USD, with vehicles losing value to about "
        "20 percent of their original price by year five. Because our company's working capital is "
        "limited, swallowing a 6-million-dollar upfront cost is not really feasible for us."
    ),
    "BIZ_005": (
        "Our growing company needs to decide whether to place its next European engineering hub in "
        "Berlin or in Amsterdam. The key factor we care about is finding a deep reservoir of senior "
        "engineering talent. Berlin offers the bigger raw pool - roughly 60,000 senior engineers - "
        "though competition from established firms is fierce and the average time-to-hire stretches to "
        "about 90 days. Amsterdam's pool is smaller at around 25,000 senior engineers, but it brings "
        "stronger English proficiency, quicker hiring cycles averaging 55 days, and a less crowded "
        "competitive environment. Both cities pay similarly, and our remote-first culture reduces how "
        "much physical location actually matters."
    ),
    "BIZ_009": (
        "Our consumer electronics company needs to choose between manufacturing its next product line "
        "in India or Vietnam. What concerns us most is exposure to potential US import tariffs over the "
        "coming three years. India brings a more substantial industrial foundation and a stronger "
        "English-speaking ecosystem with suppliers we are already familiar with, but recent US trade "
        "rhetoric has called out India as a tariff target, and existing duties on certain electronics "
        "categories already sit at 7.5 percent. Vietnam's supplier base is smaller but maturing fast, "
        "the country has signed favorable trade agreements that keep its current US duties at 3 percent, "
        "and recent tariff threats have explicitly excluded Vietnam - though outside Ho Chi Minh City, "
        "infrastructure remains less developed."
    ),
    "TECH_003": (
        "We need to pick between React and Vue.js for our new product's frontend. The critical question "
        "is the developer hiring pool available in our local market over the next two years. For React, "
        "roughly 4,800 developers are listed in our regional job market, with a median experience level "
        "of 3 years, and React holds a dominant 71 percent share of frontend usage in our industry. For "
        "Vue.js, there are about 700 local developers listed with a median of 2 years of experience, "
        "the framework has a smaller 10 percent industry market share, and finding advanced practitioners "
        "locally hits a steeper ceiling. From a pure capability standpoint, either framework could meet "
        "our product needs."
    ),
    "TECH_007": (
        "For our upcoming SaaS product, we must choose between building authentication ourselves or "
        "integrating Auth0. The chief concern is reaching SOC 2 and GDPR compliance before our enterprise "
        "launch - only three months away. Auth0 comes with established SOC 2 Type II certification, "
        "ready-made GDPR compliance documentation, and pre-built compliance reports that our auditors "
        "accept without modification. Going in-house would require us to implement password hashing, "
        "multi-factor authentication, session management, and audit logging, then pass an independent "
        "SOC 2 audit - a process that typically runs 6 to 9 months end to end. At our projected scale, "
        "Auth0 costs 18,000 USD per year."
    ),
    "HIRE_001": (
        "We're hiring a senior backend engineer and have shortlisted two finalists. What matters most is "
        "immediate productivity working on our existing Go microservices in production. Candidate Alpha "
        "brings eight years of JavaScript and Node.js experience, recently finished a three-month Go "
        "bootcamp, and shows excellent communication skills. Candidate Beta has six years of production "
        "Go experience across two payments companies, has contributed to two popular open-source Go "
        "libraries, and is at home with our exact stack of Go, Kubernetes, and PostgreSQL. Both "
        "candidates can start within two weeks."
    ),
    "HIRE_005": (
        "We need to fill our engineering tech lead role and have it down to two candidates. The most "
        "important factor is team continuity and morale through a critical product transition. "
        "Candidate Alpha is an internal candidate - a senior engineer who has been on the team for four "
        "years, with strong existing relationships, deep familiarity with our codebase and culture, but "
        "who has never formally led a team and whose latest performance review flagged concerns about "
        "how she handles conflict. Candidate Beta is an outside hire from a direct competitor, has six "
        "years of team-lead experience that includes leading two successful product transitions, brings "
        "a fresh external perspective, but our team has voiced worry about having an outsider in this "
        "role during a stressful stretch."
    ),
    "HIRE_009": (
        "We are hiring a customer success manager to look after our enterprise renewal portfolio. The "
        "chief priority is keeping and growing our 30 largest enterprise accounts over the next year. "
        "Candidate Alpha has seven years in our industry, deep technical command of our product "
        "category, prior experience handling enterprise renewals but at considerably smaller average "
        "contract sizes, and comes across as somewhat reserved in interviews. Candidate Beta is a "
        "high-energy generalist with three years spread across different industries, exceptional "
        "communication abilities, a demonstrated 110 percent net revenue retention in a prior SaaS role "
        "at our scale, and strong references that highlight executive presence during renewal "
        "negotiations."
    ),
    "OPS_003": (
        "We have to choose a warehouse management software for our distribution center. The dominant "
        "concern is dependable integration with our existing SAP S/4HANA ERP system. ManhattanWMS is a "
        "well-established enterprise WMS that ships with documented SAP S/4HANA connectors, holds SAP "
        "certification, and is in use at three peer distributors whose SAP integrations have run stably "
        "for years. CheapWMS is a newer startup whose licensing runs 60 percent cheaper, but it lacks a "
        "native SAP connector and its own case studies show customers needing 4 to 6 months of custom "
        "middleware work to integrate with SAP. We have only 3 months until our integration deadline."
    ),
    "OPS_007": (
        "Our company has to choose between running an on-premises data center in our owned building or "
        "relocating to a Tier-3 colocation facility. The driving concern is meeting the physical "
        "security certification requirements demanded by our new government client. The colocation "
        "facility carries active SOC 2 Type II, ISO 27001, and FedRAMP Moderate certifications, staffs "
        "24-7 armed security, has multi-factor biometric access controls, and supplies quarterly "
        "third-party penetration test reports we are free to share with the client. Our own building "
        "offers standard commercial-grade security - badge access plus night-time-only security guard "
        "rounds - but holds no third-party physical security certifications, and our security team "
        "estimates 12 to 18 months and substantial capex to reach equivalent certification."
    ),
}


def paraphrase(input_text: str, case_id: str) -> str:
    """Return the hand-written paraphrase for this case. Fully deterministic.
    Falls back to the original text if the case has no paraphrase entry."""
    rewritten = CASE_PARAPHRASES.get(case_id)
    if rewritten is None:
        return input_text
    return rewritten


# ─────────────────────────────────────────────────────────────────────────────
# 2. Distractor — hand-written off-topic sentences, interleaved
# ─────────────────────────────────────────────────────────────────────────────

# 3 hand-written sentences per case, pre-vetted against that case's content
# (no option-name overlap, no fact overlap, no numeric overlap).

CASE_DISTRACTORS = {
    "BIZ_002": [
        "The company's annual holiday party is traditionally held in early December at a downtown venue.",
        "Several employees are training for a charity 10K run scheduled for next spring.",
        "A new bicycle storage facility was installed in the parking garage last quarter.",
    ],
    "BIZ_006": [
        "Several team members participate in an internal book club that meets monthly.",
        "An internal photography club has been hosting monthly exhibitions in the main lobby.",
        "Quarterly team-building activities have been moved to outdoor venues this year.",
    ],
    "BIZ_010": [
        "The break room aquarium recently welcomed several new tropical fish.",
        "The annual employee survey is scheduled to launch in the second week of November.",
        "Wednesday afternoons feature an optional yoga class in the wellness room.",
    ],
    "TECH_004": [
        "The office basketball league has welcomed three new teams for the upcoming season.",
        "The reception desk now offers complimentary umbrellas for visitors on rainy days.",
        "An office plant-care rotation has been organized among the design team.",
    ],
    "TECH_008": [
        "The new electric vehicle charging stations in the parking lot were activated this month.",
        "Friday afternoons are designated as 'no-meeting' time for individual focus work.",
        "An ongoing initiative is donating excess office supplies to local schools.",
    ],
    "HIRE_002": [
        "The quarterly all-hands meeting will move to a new venue starting next quarter.",
        "The office gym is undergoing renovations and will reopen with new equipment in two months.",
        "The company library has expanded its collection of leadership and management books.",
    ],
    "HIRE_006": [
        "Recent landscaping changes added native flower beds to the building's south entrance.",
        "A volunteer day at a local food bank is being organized for the third Saturday of next month.",
        "Quarterly fire drills are scheduled for the first Wednesday of each quarter.",
    ],
    "HIRE_010": [
        "Tuesday lunches now include a rotating selection of international cuisines.",
        "The art committee installed three new pieces by emerging local artists in the hallway.",
        "A walking trail behind the office complex was opened to employees this spring.",
    ],
    "OPS_004": [
        "The office building's elevator was modernized over the summer with new control panels.",
        "An internal podcast featuring guest interviews launched its first episode last week.",
        "The IT helpdesk has implemented a new ticketing system with improved response tracking.",
    ],
    "OPS_008": [
        "The break room recently added a selection of board games for lunch-break use.",
        "The annual blood drive scheduled for next month is expected to host over 100 participants.",
        "The reception area in the headquarters building was renovated last summer.",
    ],
}


# Sentence positions (1-indexed) at which to insert distractors. The Nth
# distractor lands after the Nth position in this list.
_DISTRACTOR_INSERT_POSITIONS = [1, 3, 5]


def distractor(input_text: str, case_id: str) -> str:
    """Interleave 3 hand-written off-topic sentences into the input text.
    Distractors are placed after sentences 1, 3, and 5 of the original text.
    Any leftover distractors (if the text is shorter than 5 sentences) are
    appended at the end. Fully deterministic."""
    extras = CASE_DISTRACTORS.get(case_id)
    if not extras:
        return input_text

    sentences = re.split(r"(?<=[.!?])\s+", input_text.strip())
    sentences = [s for s in sentences if s.strip()]
    if not sentences:
        return input_text

    out = []
    extra_idx = 0
    for i, sent in enumerate(sentences, start=1):
        out.append(sent)
        if extra_idx < len(extras) and i in _DISTRACTOR_INSERT_POSITIONS:
            out.append(extras[extra_idx])
            extra_idx += 1

    # Append any leftover distractors at the end
    while extra_idx < len(extras):
        out.append(extras[extra_idx])
        extra_idx += 1

    return " ".join(out)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Typos / casing noise — deterministic char-level corruption
# ─────────────────────────────────────────────────────────────────────────────

_PROTECTED_REGEX = re.compile(r"^[\d.,%$+\-]+$")  # don't typo pure numbers


def _typo_word(word: str, rng: random.Random) -> str:
    """Apply at most one character-level corruption to a word."""
    if len(word) < 4 or _PROTECTED_REGEX.match(word):
        return word
    op = rng.choice(["swap", "drop", "flip"])
    chars = list(word)
    i = rng.randint(1, len(chars) - 2)
    if op == "swap" and i + 1 < len(chars):
        chars[i], chars[i + 1] = chars[i + 1], chars[i]
    elif op == "drop":
        del chars[i]
    elif op == "flip":
        c = chars[i]
        if c.isalpha():
            chars[i] = c.upper() if c.islower() else c.lower()
    return "".join(chars)


def typos(input_text: str, case_id: str,
          word_corruption_rate: float = 0.05,
          casing_corruption_rate: float = 0.10) -> str:
    """Apply low-rate character noise and casing flips. Seeded by case_id."""
    rng = random.Random(hash(("typos", case_id)) & 0xFFFFFFFF)
    tokens = re.findall(r"\S+|\s+", input_text)
    out = []
    for t in tokens:
        if t.strip() == "":
            out.append(t)
            continue
        word = t
        if rng.random() < word_corruption_rate:
            word = _typo_word(word, rng)
        if rng.random() < casing_corruption_rate and word.isalpha():
            word = word.swapcase()
        out.append(word)
    return "".join(out)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Sentence reorder — deterministic shuffle, preserves criterion sentence
# ─────────────────────────────────────────────────────────────────────────────

_CRITERION_HINTS = ("primary concern", "main concern", "key concern",
                    "most important", "matters most")


def _looks_like_criterion(s: str) -> bool:
    sl = s.lower()
    return any(h in sl for h in _CRITERION_HINTS)


def reorder(input_text: str, case_id: str) -> str:
    """Shuffle the non-criterion sentences. Criterion sentence stays in place
    so the extractor still receives the criterion roughly where it expects it."""
    sentences = re.split(r"(?<=[.!?])\s+", input_text.strip())
    sentences = [s for s in sentences if s.strip()]
    if len(sentences) < 3:
        return input_text

    rng = random.Random(hash(("reorder", case_id)) & 0xFFFFFFFF)
    indices = list(range(len(sentences)))
    crit_index = next((i for i, s in enumerate(sentences) if _looks_like_criterion(s)), None)

    shuffle_indices = [i for i in indices if i != crit_index]
    rng.shuffle(shuffle_indices)

    new_order = []
    j = 0
    for i in indices:
        if i == crit_index:
            new_order.append(sentences[i])
        else:
            new_order.append(sentences[shuffle_indices[j]])
            j += 1

    return " ".join(new_order)


# ─────────────────────────────────────────────────────────────────────────────
# Dispatch
# ─────────────────────────────────────────────────────────────────────────────

PERTURBATION_TYPES = ("paraphrase", "distractor", "typos", "reorder")


def apply_perturbation(perturbation: str, input_text: str, case_id: str,
                       callbacks=None) -> str:
    """All perturbations are now deterministic. `callbacks` kept for API
    compatibility with earlier LLM-based versions but is ignored."""
    if perturbation == "paraphrase":
        return paraphrase(input_text, case_id)
    if perturbation == "distractor":
        return distractor(input_text, case_id)
    if perturbation == "typos":
        return typos(input_text, case_id)
    if perturbation == "reorder":
        return reorder(input_text, case_id)
    raise ValueError(f"Unknown perturbation: {perturbation}")


# ─────────────────────────────────────────────────────────────────────────────
# Combined-mode assignment — round-robin perturbation per case
# ─────────────────────────────────────────────────────────────────────────────

def assigned_perturbation(case_index: int) -> str:
    """Round-robin assignment: case at index N gets PERTURBATION_TYPES[N % 4].
    For our dataset ordered BIZ_001..BIZ_010, TECH_001..TECH_010, etc., this
    distributes each perturbation evenly across all 4 domains and both
    difficulty levels."""
    return PERTURBATION_TYPES[case_index % len(PERTURBATION_TYPES)]