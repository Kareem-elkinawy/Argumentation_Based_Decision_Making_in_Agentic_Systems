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
    "BIZ_002": (
        "Our SaaS company needs to choose between Germany or France as our next European market. "
        "Short-term revenue growth in the first 18 months is the deciding factor. Germany has a larger "
        "software market with stronger per-company purchasing power, but enterprise sales cycles stretch "
        "to nine months and procurement moves slowly. France has a slightly smaller market with lower "
        "average deal sizes, but sales cycles run just four months, our French-speaking sales lead is "
        "free to start immediately, and two warm enterprise leads are waiting in Paris. We have 20 months "
        "of runway remaining."
    ),
    "BIZ_003": (
        "We are deciding between Stripe or building our own payment processor for our marketplace. "
        "What matters most is how quickly we can get payments live for customers. Stripe offers a fully "
        "managed API with documented integration paths supporting our required currencies, and typical "
        "integrations finish in two to four weeks. Building in-house would demand PCI-DSS certification, "
        "multiple banking partnerships, and our team projects six to nine months of engineering effort. "
        "We must go live within the next quarter to satisfy investor milestones."
    ),
    "BIZ_004": (
        "Our consumer brand is weighing TikTok against LinkedIn as the lead paid channel for our "
        "upcoming campaign. Our core goal is reaching Gen-Z consumers between 18 and 24 years old. "
        "TikTok shows that 60 percent of its active users are under 25, and our pilot there delivered "
        "a 4.2 percent engagement rate. LinkedIn serves a professional audience with a median user age "
        "above 35, and our pilot garnered just a 0.3 percent engagement rate among under-25s. The "
        "campaign budget is set at 200,000 USD."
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
    "BIZ_006": (
        "Our hardware company must decide between LocalCo, a domestic supplier, and OverseasCo, a "
        "supplier from another continent. Resilience against shipping disruptions is the critical factor. "
        "LocalCo ships by truck in three days, guarantees 30 days of safety stock by contract, and has "
        "maintained a perfect delivery record for five years. OverseasCo charges 22 percent less but "
        "ships by ocean freight with a 35-day transit, suffered three multi-week delays in the last 18 "
        "months due to port congestion, and offers no safety-stock guarantee. Our production line "
        "requires an uninterrupted component supply."
    ),
    "BIZ_007": (
        "We need to choose a CRM between HubSpot and Salesforce. Our key requirement is enterprise "
        "scalability to support over 500 sales reps as we grow. HubSpot has an easy-to-use interface "
        "and lower per-seat pricing, but documented performance problems emerge above 200 active users "
        "and its custom-object support is limited. Salesforce handles tens of thousands of users at large "
        "enterprises, provides fine-grained role-based permissions, and supports deep customization via "
        "Apex and flows, though per-seat licensing costs roughly three times more than HubSpot. Our "
        "sales operations team knows both platforms well."
    ),
    "BIZ_008": (
        "Our B2B analytics company is weighing a flat monthly subscription against a usage-based pricing "
        "model. The core concern is how well revenue mirrors the value customers actually extract from "
        "the platform. Flat subscriptions deliver predictable revenue and simpler procurement "
        "conversations, but customer interviews reveal that heavy users pay the same as light users — "
        "the top 15 percent of accounts account for 80 percent of platform load. Usage-based pricing "
        "scales with queries processed and data ingested, directly matches how customers measure value, "
        "and is the model adopted by most recently funded competitors. Our finance team has confirmed "
        "both approaches are operationally viable."
    ),
    "BIZ_010": (
        "We are considering two acquisition targets: BigBrand, an established consumer brand, or "
        "SmallStartup, a 30-person AI research company. The deciding factor is obtaining rare technical "
        "AI talent for our core platform team. BigBrand brings 2 million customers and strong name "
        "recognition, but its engineering staff is 90 percent traditional web-stack developers with no "
        "AI research publications and high expected post-merger attrition. SmallStartup fields 22 "
        "engineers, including 4 with peer-reviewed ML research, proprietary frameworks that other AI "
        "companies license, and signed retention agreements lasting 36 months post-acquisition. "
        "Purchase prices are comparable."
    ),
    "TECH_001": (
        "We are choosing between MongoDB and PostgreSQL as the primary database for a financial "
        "reporting platform. The deciding factor is strong data consistency for monetary transactions. "
        "MongoDB offers a flexible schema and easy horizontal scaling but defaults to eventual "
        "consistency and provides limited multi-document ACID guarantees. PostgreSQL delivers full ACID "
        "compliance, mature transactional guarantees, and a decades-long track record in banking, though "
        "it scales horizontally with more difficulty and requires a stricter schema. Our team has "
        "roughly equivalent experience with both."
    ),
    "TECH_002": (
        "We must decide between AWS managed services and a self-hosted Kubernetes cluster on bare metal "
        "for our new platform. The primary consideration is deploying a working production stack within "
        "a six-month window. AWS provides managed databases, load balancers, queues, and authentication "
        "with infrastructure-as-code templates our team has already used. Going self-hosted requires us "
        "to procure hardware, build out the Kubernetes control plane, and configure observability and "
        "security from scratch — our DevOps team estimates 8 to 10 months before we reach feature "
        "parity. Production must be live within six months to satisfy a regulatory deadline."
    ),
    "TECH_004": (
        "We need to select a message queue for our event-processing platform, choosing between Kafka "
        "and RabbitMQ. The critical question is whether the system can sustain high-throughput event "
        "streaming above one million events per second. Kafka is log-based, has been proven at tens of "
        "millions of events per second at major tech companies, and supports native horizontal "
        "partitioning. RabbitMQ is a traditional message broker optimized for low-latency task queues, "
        "typically handling up to about 50,000 messages per second per node, and is operationally "
        "simpler for smaller workloads. Our projected sustained throughput at launch is approximately "
        "2 million events per second."
    ),
    "TECH_005": (
        "We are choosing the implementation language for a new latency-critical service, deciding "
        "between Rust and Go. Our primary goal is achieving the lowest possible p99 latency under heavy "
        "concurrent load. Rust offers zero-cost abstractions, no garbage collector, and independent "
        "benchmarks show p99 latencies 20 to 30 percent lower than comparable Go workloads. Go's "
        "garbage collector introduces small but measurable pauses, though Go ships with mature "
        "concurrency primitives, supports faster development velocity given our team's existing "
        "experience, and is used across every other service in our stack. Our team has limited "
        "Rust experience."
    ),
    "TECH_006": (
        "We must choose between Docker plus Kubernetes containerized deployment and bare virtual "
        "machines for our new web service. The deciding concern is how quickly the system can scale "
        "horizontally during sudden traffic spikes. Kubernetes autoscalers can bring new replicas online "
        "in 15 to 30 seconds, support rolling deployments with no downtime, and connect to our existing "
        "observability stack. Bare VMs require image baking and provisioning averaging 4 to 6 minutes "
        "per new instance, and our load balancer would require custom scripting to register new VMs. "
        "Our traffic profile includes 5x spikes within minute-long windows driven by marketing campaigns."
    ),
    "TECH_008": (
        "Our four-person mobile team must choose between building separate native iOS and Android apps "
        "or using React Native for cross-platform development. The key concern is shipping feature parity "
        "on both platforms as quickly as possible with our current team. Native development means two "
        "independent codebases with separate iOS and Android engineers, and prior comparable projects "
        "took our team around 8 months. React Native lets our existing JavaScript engineers ship a "
        "single codebase to both platforms — similar projects at the same headcount have launched in "
        "approximately 4 months — and the app's interactions are standard list-and-form patterns with "
        "no platform-specific animations needed. Native performance advantages are not relevant for "
        "our use case."
    ),
    "TECH_009": (
        "Our media platform must choose between Amazon S3 and Cloudflare R2 for storing 800 terabytes "
        "of user-uploaded video served worldwide. What matters most is egress bandwidth cost over the "
        "next 12 months. S3 charges 0.09 USD per gigabyte for internet egress, has the richest "
        "integration ecosystem, and our codebase already uses S3 SDKs throughout. R2 charges zero for "
        "egress bandwidth and offers an S3-compatible API our code would work against with minimal "
        "configuration changes, but is a newer service with a less established track record at our "
        "scale and fewer third-party integration tools."
    ),
    "TECH_010": (
        "Our two-engineer startup needs to decide between self-hosting Elasticsearch or using Algolia "
        "for product search. The primary concern is zero-ops simplicity given our small team. "
        "Elasticsearch is open-source with no license fee and highly configurable for relevance tuning, "
        "and our lead engineer has used it before, but it requires operating clusters, managing upgrades, "
        "handling index sharding, and maintaining search uptime on call. Algolia is fully managed with "
        "no infrastructure work, sensible out-of-the-box relevance, and costs 600 USD per month at our "
        "projected scale — our engineers would spend zero hours on infrastructure, though deep relevance "
        "customization is more constrained than Elasticsearch."
    ),
    "HIRE_002": (
        "We are hiring a junior developer for our product team. Getting working features shipped in the "
        "first 90 days is the top priority. Candidate Alpha is a bootcamp graduate who has published six "
        "completed side projects on GitHub — two of them with real users — and contributes to "
        "open-source weekly. Candidate Beta earned a strong CS degree from a reputable university with "
        "top marks in algorithms and theory but has no shipped projects, no public code, and describes "
        "themselves as more interested in research than in building products. Both candidates scored "
        "similarly in communication screening."
    ),
    "HIRE_003": (
        "We are hiring a senior product manager and have two finalists. The main requirement is "
        "successfully leading our new B2B enterprise product launch over the next 12 months. Candidate "
        "Alpha has shipped three B2B SaaS products to enterprise customers at companies similar in size "
        "to ours, navigated procurement and security reviews directly, and holds references from "
        "VP-level buyers in our target market. Candidate Beta has eight years of strong B2C consumer "
        "product experience with two viral consumer apps and deep growth-hacking skills, but has never "
        "sold into enterprise procurement and has no experience with security reviews. Both candidates "
        "meet our baseline on culture and communication."
    ),
    "HIRE_004": (
        "We are filling a senior product designer role for our investment app redesign. What matters "
        "most is regulatory-aware UX design for retail investment products. Candidate Alpha spent six "
        "years at two fintech startups designing investment dashboards, has cleared FINRA and SEC "
        "compliance review three times, and published a case study on disclosure-heavy interface design. "
        "Candidate Beta has eight years at leading gaming studios crafting engaging onboarding and "
        "progression systems with impressive portfolio polish, but no exposure to financial regulation, "
        "compliance review, or fiduciary disclosure constraints. Both candidates are senior-level with "
        "strong visual design portfolios."
    ),
    "HIRE_006": (
        "Our company must choose between a structured hybrid model with two required office days or "
        "going fully remote. The core concern is effectively onboarding the 14 new graduate engineers "
        "starting next quarter. Under hybrid, new graduates would work alongside senior engineers and "
        "team leads in person on Tuesdays and Thursdays — engineering managers consider this critical "
        "for early-career mentorship based on prior experience. Full remote offers geographic "
        "flexibility and lower commute costs, but our last fully remote graduate cohort saw 35 percent "
        "attrition within 12 months versus 8 percent for the prior in-office cohort, with exit "
        "interviews pointing to isolation and insufficient mentorship."
    ),
    "HIRE_007": (
        "We are hiring a sales representative for our planned German market expansion, and the deciding "
        "factor is winning enterprise deals in Germany in the first year. Candidate Alpha is a generalist "
        "with seven years of solid domestic enterprise sales, does not speak German, has never sold into "
        "the EU, and has no existing German enterprise contacts. Candidate Beta speaks German and English "
        "fluently, has eight years of enterprise SaaS sales experience across the DACH region, maintains "
        "an established network that includes four prior buyer-side relationships at our target German "
        "accounts, and has lived in Munich for the past decade. Both candidates passed our character "
        "and team-fit screens."
    ),
    "HIRE_008": (
        "We are hiring a data scientist to own productionizing our ML pipeline. The paramount concern "
        "is shipping our existing models reliably to production within the next two quarters. Candidate "
        "Alpha holds a PhD in statistics with strong publications in causal inference and deep "
        "theoretical expertise in experimental design but has never deployed a model and self-describes "
        "as research-focused. Candidate Beta brings five years as a senior ML engineer with hands-on "
        "MLOps expertise in model serving, monitoring, A/B test deployment, and has shipped a dozen "
        "production models at scale, though she holds only a master's degree and has limited research "
        "publications. Our models were built by the research team and simply need to ship."
    ),
    "HIRE_010": (
        "We must fill our VP of Engineering role and have narrowed to two candidates. What matters most "
        "is scaling the engineering organization from 20 to 80 engineers over the next 18 months. "
        "Candidate Alpha is an external hire who has grown an engineering organization from 30 to 200 "
        "at a comparable-stage SaaS company, brings a network of senior engineering leaders willing to "
        "join with her, though references describe her as occasionally heavy-handed during scaling "
        "pushes. Candidate Beta is an internal promotion of our current engineering director, with "
        "three years at the company, strong culture alignment, deep technical credibility with the "
        "existing team, but has managed at most 25 people and has no experience leading 4x growth."
    ),
    "OPS_001": (
        "We need to choose a parcel shipping partner for our e-commerce business. On-time delivery "
        "reliability for next-day shipments is the deciding criterion. SwiftShip reports a 96 percent "
        "on-time rate for next-day service, covers next-day delivery in 47 of 50 states, and offers "
        "automated real-time tracking. BudgetPost charges 30 percent less per parcel but posts on-time "
        "rates between 70 and 80 percent for next-day shipments, covers only 30 states with next-day "
        "service, and provides tracking that updates once daily. Late deliveries are the most common "
        "customer complaint."
    ),
    "OPS_002": (
        "Our company must decide between leasing office space downtown or in a suburban business park. "
        "The primary factor is whether most employees can keep their commute to under 45 minutes each "
        "way. Downtown is reachable in under 30 minutes by public transit for 78 percent of current "
        "employees according to HR survey data, sits at the junction of three major transit lines, and "
        "has bike-share on site. The suburban park is car-only with no public transit within walking "
        "distance; employee mapping shows average car commutes of 55 to 70 minutes, and 40 percent of "
        "employees say they would consider leaving if moved there. Rent is similar at both locations."
    ),
    "OPS_004": (
        "We must select a daily catering vendor for our 180-person office. The primary concern is "
        "reliably accommodating the diverse dietary requirements of our team, which include documented "
        "vegan, halal, kosher, gluten-free, and severe nut-allergy needs. PremiumCater maintains "
        "separate sealed preparation areas for halal and kosher meals, labels daily menus with full "
        "allergen information, operates a dedicated nut-free preparation line, and is referenced by "
        "three large tech offices with comparable requirements. BudgetCater is 35 percent cheaper per "
        "meal and offers a daily vegetarian option, but does not support kosher preparation, runs all "
        "food through shared kitchen equipment, and handles nuts on a shared line. HR has identified "
        "11 employees with strict dietary or allergy requirements."
    ),
    "OPS_005": (
        "Our 80-person office must decide between leasing enterprise printer-copier units or purchasing "
        "mid-tier multifunction printers outright. Total cost of ownership over three years is the main "
        "concern. The lease covers three units at 1,000 USD per month, including service, toner, and "
        "parts with no exposure to unexpected repair costs — a three-year total of 36,000 USD. "
        "Purchasing three mid-tier units costs 12,000 USD upfront, with estimated annual consumables "
        "of 5,000 USD and average annual service calls of 4,000 USD based on industry data, summing "
        "to 39,000 USD expected over three years, with additional exposure to surprise repair costs. "
        "The 12,000 USD upfront purchase also puts pressure on our quarterly cash flow."
    ),
    "OPS_006": (
        "We must decide whether to scale our in-house customer support team or outsource to a "
        "specialized BPO partner. The key question is whether we can achieve 24-hour multilingual "
        "coverage in English, Spanish, French, German, and Mandarin within 90 days. Building in-house "
        "would mean recruiting 14 additional reps across several language skills, and average local "
        "recruiting timelines suggest 4 to 6 months to fill the positions; we currently have no staff "
        "in two of the five required languages. The BPO partner already runs a 24-7 multilingual center "
        "with native-speaker coverage in all five languages, can have our account up and running in "
        "30 days, and offers documented SLAs we can incorporate into customer contracts."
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
    "OPS_008": (
        "Our 200-person hybrid office must choose between managing conference room and desk bookings "
        "with shared Excel spreadsheets or adopting Robin, a dedicated workspace booking SaaS. The main "
        "concern is running daily hybrid scheduling without double-bookings or wasted space. Excel is "
        "free, familiar to our office manager, and is our current tool, but over the last quarter we "
        "logged 47 double-booking incidents, 23 percent average unused desk time on busy days, and "
        "three conference room conflicts escalated to leadership. Robin costs 5 USD per employee per "
        "month — 1,000 USD monthly total — automatically prevents double-bookings, integrates with "
        "our calendar and door access systems, and peer offices have eliminated double-booking within "
        "their first month."
    ),
    "OPS_009": (
        "Our manufacturing operation must choose between continuing our just-in-time inventory approach "
        "or moving to a safety-stock buffer model for critical components. Supply chain disruption "
        "resilience, given the volatility of the past two years, is what matters most. Just-in-time "
        "minimizes working capital tied up in inventory, has served us well for a decade under stable "
        "conditions, and our finance team prefers the cash-flow profile. Switching to safety-stock "
        "would add an estimated 1.2 million USD of working capital, but it would protect against the "
        "multi-week supplier disruptions we experienced in three of the past 24 months, each of which "
        "cost roughly 800,000 USD in delayed shipments. Industry reports indicate continued supply "
        "disruption risk for the next 18 to 24 months."
    ),
    "OPS_010": (
        "Our 150-person company must decide between contracting a corporate travel agent or rolling out "
        "a self-booking platform like TravelPerk. The core challenge is balancing traveler autonomy and "
        "booking speed with policy compliance. Using a travel agent gives every booking a human review "
        "and enforces compliance at a 99 percent rate in our pilot, but average booking time is 2.5 "
        "business days due to back-and-forth communication. TravelPerk allows instant booking within "
        "preset policy guardrails, with average booking time under 5 minutes, though pilot data shows "
        "84 percent policy compliance with the remaining cases being minor infractions such as "
        "preferred-vendor bypass. Employee satisfaction in the pilot was 4.6 out of 5 for self-booking "
        "versus 2.9 for the agent."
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
    "BIZ_001": [
        "The break room recently added a new espresso machine that has become a daily gathering point.",
        "An art committee installed three watercolor paintings in the upstairs corridor.",
        "The annual employee photography contest received over fifty submissions this year.",
    ],
    "BIZ_002": [
        "The office plants on the third floor were rearranged after a recent decorative refresh.",
        "The cafeteria introduced a new soup of the day rotation last Monday.",
        "A bird feeder station was installed outside the lobby windows last spring.",
    ],
    "BIZ_003": [
        "The reception area received new artwork donated by a local artist last week.",
        "The water dispensers throughout the building were replaced with filtered models.",
        "An office garden volunteer group meets every other Saturday in the courtyard.",
    ],
    "BIZ_004": [
        "The hallway carpets were replaced last weekend with a more durable woven material.",
        "The library nook in the lobby acquired several new fiction titles this month.",
        "A staff cooking class is being organized for the first Friday of next month.",
    ],
    "BIZ_005": [
        "The wellness room added a meditation cushion collection donated by a local studio.",
        "The annual holiday tree decorating event takes place in early December.",
        "A new mural was painted on the south wall of the main staircase last weekend.",
    ],
    "BIZ_006": [
        "The lobby aquarium was cleaned and restocked with three new tropical fish.",
        "An indoor herb planter was installed in the main kitchen by the wellness committee.",
        "The annual charity bake sale raised funds for a local animal shelter this year.",
    ],
    "BIZ_007": [
        "The lounge library extended its borrowing period to two weeks for all books.",
        "A new bird-watching club has begun meeting in the courtyard on Wednesday mornings.",
        "The break room ceiling lights were upgraded to a warmer color temperature.",
    ],
    "BIZ_008": [
        "The decorative plants in the main hallway were watered and repotted last month.",
        "An annual costume day was scheduled for the last Friday of October.",
        "The community garden behind the building added two new vegetable beds this spring.",
    ],
    "BIZ_009": [
        "The lobby reception desk was refurbished with a new oak finish last weekend.",
        "A daily fresh fruit basket has been added to the third-floor kitchen.",
        "The annual art exhibition will open in the main lobby next Friday.",
    ],
    "BIZ_010": [
        "The garden patio behind the building added new picnic tables for outdoor lunches.",
        "A monthly birthday celebration is held in the main break room on the first Friday.",
        "The hallway photo gallery was updated with prints from a local nature photographer.",
    ],
    "TECH_001": [
        "The flower beds outside the main entrance were replanted with seasonal varieties.",
        "A new ping pong table arrived in the recreation area last Tuesday.",
        "The annual employee picnic will be held in the city park on the last Saturday of June.",
    ],
    "TECH_002": [
        "The lobby fish tank received two new clownfish last week.",
        "A weekly Spanish language conversation group meets every Friday at lunchtime.",
        "The garden walkway lights were upgraded to solar-powered units this spring.",
    ],
    "TECH_003": [
        "A new collection of board games was added to the lounge area last weekend.",
        "The wall paint in the conference rooms was refreshed during the long weekend.",
        "Tuesday yoga sessions in the wellness room now include guided breathing exercises.",
    ],
    "TECH_004": [
        "The community herb garden expanded with three new planters last weekend.",
        "An office choir is being organized for monthly informal performances during lunch.",
        "The lobby couches were reupholstered with a new sustainable fabric this month.",
    ],
    "TECH_005": [
        "The cafeteria salad bar now features a daily rotating dressing selection.",
        "A new succulent collection was placed across the windowsills of the south wing.",
        "The annual charity 5K run was scheduled for the third Sunday of May this year.",
    ],
    "TECH_006": [
        "The lobby grand piano received its annual tuning by a local technician last week.",
        "A new community library shelf was added near the main reception.",
        "The rooftop garden grew its first tomato harvest of the season last weekend.",
    ],
    "TECH_007": [
        "A new flower arrangement service delivers fresh blooms to the lobby every Monday.",
        "The annual employee chili cookoff will return in the second week of November.",
        "The west wing hallway was repainted in a soft sage green over the weekend.",
    ],
    "TECH_008": [
        "The reception garden received four new ornamental shrubs this spring.",
        "A monthly chess club meets on the second Wednesday in the main lounge.",
        "The annual office bake-off competition is scheduled for the end of next month.",
    ],
    "TECH_009": [
        "The patio umbrellas were replaced with sturdier weather-resistant models this spring.",
        "A book exchange shelf was installed in the lobby for staff to swap personal reading.",
        "The annual photography contest theme this year is 'urban landscapes'.",
    ],
    "TECH_010": [
        "A small succulent garden was placed on each lounge table last Friday.",
        "The lobby clock was replaced with a new modernist design imported from Italy.",
        "Monthly potluck lunches now alternate between sweet and savory themes.",
    ],
    "HIRE_001": [
        "The break room mini-fridge was replaced with a larger model last weekend.",
        "An office knitting circle meets every other Thursday during lunch hours.",
        "The garden volunteer group planted spring bulbs in the front beds this October.",
    ],
    "HIRE_002": [
        "The annual holiday potluck will feature a dessert competition this year.",
        "A new bird feeder near the courtyard window has attracted several finch species.",
        "The lobby's decorative fountain was cleaned and serviced last Monday morning.",
    ],
    "HIRE_003": [
        "The cafeteria added a soup-of-the-week rotation to the daily menu this October.",
        "An office gardening club planted three new fruit trees in the back patio.",
        "The lobby wall received a fresh coat of cream-colored paint last weekend.",
    ],
    "HIRE_004": [
        "The lounge library acquired five new biographies this month for the lending shelf.",
        "A monthly trivia night is being organized in the main lounge starting in November.",
        "New cushions were added to the reading nook benches by the front windows.",
    ],
    "HIRE_005": [
        "The annual garden party will be held in the back courtyard in late June.",
        "A new puzzle table was installed in the lounge area for weekend visitors.",
        "The lobby aquarium received a new piece of decorative driftwood last week.",
    ],
    "HIRE_006": [
        "The community garden harvested its first batch of cherry tomatoes last Saturday.",
        "An indoor herb wall is being installed in the main kitchen next month.",
        "The annual art exhibit will feature watercolors and pastels this year.",
    ],
    "HIRE_007": [
        "The decorative wall clocks in the meeting rooms were synchronized last Thursday.",
        "A new collection of cookbooks was donated to the staff library this month.",
        "The lobby grand piano was retuned by a visiting technician last Friday.",
    ],
    "HIRE_008": [
        "The flower planters near the entrance were repainted in a soft terracotta color.",
        "An office book club selected next month's reading as a classic mystery novel.",
        "The community garden expanded with two new raised beds for winter vegetables.",
    ],
    "HIRE_009": [
        "The lobby holiday tree decoration party is scheduled for early December.",
        "A new community recipe-sharing board was hung in the main break room.",
        "The garden patio added three new wooden benches under the oak trees.",
    ],
    "HIRE_010": [
        "The lobby flower arrangement is changed weekly by a local florist.",
        "A new community puzzle wall will be installed in the lounge next quarter.",
        "The annual fall pumpkin carving event takes place on the last Friday of October.",
    ],
    "OPS_001": [
        "The lobby succulent display was refreshed with three new varieties this month.",
        "An office walking group meets every Tuesday morning before the workday begins.",
        "The break room received a new tea collection donated by a local importer.",
    ],
    "OPS_002": [
        "The lobby reception flowers are changed every Tuesday by a local florist.",
        "A monthly potluck breakfast was added to the first-Friday tradition this year.",
        "The annual photography contest accepts entries until the end of next month.",
    ],
    "OPS_003": [
        "The garden patio added a new pergola structure for outdoor lunch gatherings.",
        "A monthly community game night was added to the social calendar.",
        "The lobby art display was rotated this week with prints from a local photographer.",
    ],
    "OPS_004": [
        "The community garden volunteer team will meet next Saturday for spring planting.",
        "A new sculpture was unveiled in the lobby courtyard during last week's open house.",
        "The annual book swap will take place in the main lounge next Tuesday.",
    ],
    "OPS_005": [
        "The lobby ficus tree was repotted and relocated to receive more natural light.",
        "A monthly trivia evening starts next quarter, hosted in the main lounge.",
        "The hallway benches received new cushions in a soft navy blue fabric.",
    ],
    "OPS_006": [
        "The lobby wall was redecorated with photographs of regional landscapes.",
        "A bird-feeding station was installed outside the third-floor windows.",
        "A new collection of board games was added to the recreation room this week.",
    ],
    "OPS_007": [
        "The garden bench near the koi pond was replaced with a new wooden design.",
        "A monthly recipe contest will begin in the main kitchen next month.",
        "The lobby fish tank received two new angelfish from a specialist supplier.",
    ],
    "OPS_008": [
        "The garden patio added five new flower planters in a soft pink ceramic finish.",
        "A monthly art night is being organized in the main lounge starting January.",
        "The lobby grand piano was tuned by a visiting professional last Thursday.",
    ],
    "OPS_009": [
        "The community herb garden added new basil and rosemary plants last weekend.",
        "A monthly recipe contest is being organized in the main staff kitchen.",
        "The lobby fish tank received a new piece of coral decoration last Tuesday.",
    ],
    "OPS_010": [
        "The lobby orchid display was refreshed with three new white phalaenopsis varieties.",
        "A new community board games corner was set up in the main lounge area.",
        "The garden wildflower bed bloomed with cosmos and zinnias this past weekend.",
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