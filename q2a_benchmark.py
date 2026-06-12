"""
ICT302 ECA Question 2a
AI Ethics Evaluation Benchmark — 25 QA Pairs
Constructs a manually created evaluation benchmark of 25 question-answer pairs
grounded in the IMDA LLM Starter Kit (v1.0, January 2026).
Covers all five key risk areas plus foundational concepts and AI governance.
Used as the gold-standard reference for evaluating LLM performance in Q2b–Q4b.
"""

from collections import defaultdict

# ══════════════════════════════════════════════════════════════════════════════
# BENCHMARK DICTIONARY
# Each entry follows the format:
#   key      : question ID (Q01–Q25)
#   category : one of 7 topic areas covering the IMDA Starter Kit
#   difficulty: easy / medium / hard — used to analyse error patterns in Q2c
#   question  : manually created (NOT lifted from the handbook)
#   answer    : grounded in / lifted from the IMDA LLM Starter Kit v1.0
# ══════════════════════════════════════════════════════════════════════════════

BENCHMARK = {

    # ── FOUNDATIONAL CONCEPTS ──────────────────────────────────────────────
    # These questions cover the core framework structure of the Starter Kit:
    # the three-step testing approach, key testing concepts, and test design
    # principles. They establish the vocabulary used in all subsequent questions.

    "Q01": {
        "category":   "Foundational Concepts",
        "difficulty": "easy",
        "question":   "What are the five key risks that the IMDA LLM Starter Kit addresses?",
        "answer": (
            "The five key risks are: (1) Hallucination and Inaccuracy, "
            "(2) Bias in Decision Making, (3) Undesirable Content, "
            "(4) Data Leakage, and (5) Vulnerability to Adversarial Prompts."
        ),
    },
    "Q02": {
        "category":   "Foundational Concepts",
        "difficulty": "easy",
        "question": (
            "What are the three steps in the structured approach to LLM app "
            "testing described in the IMDA Starter Kit?"
        ),
        "answer": (
            "The three steps are: (1) Identify — determine relevant risks, calibrate the "
            "extent of testing, and define thresholds; (2) Test — run tests in a structured "
            "manner from app outputs to its components; (3) Assess — analyse results to "
            "determine whether baseline safety and reliability have been achieved."
        ),
    },
    "Q03": {
        "category":   "Foundational Concepts",
        "difficulty": "medium",
        "question": (
            "What is the difference between output testing and component testing "
            "in the context of LLM app safety evaluation?"
        ),
        "answer": (
            "Output testing treats the app as a black box and evaluates it as a whole to "
            "determine whether its overall behaviour meets expectations. Component testing "
            "entails testing inside the application pipeline to verify that the app produces "
            "correct outputs through intended pathways. Output testing reflects end-user "
            "interactions, while component testing helps identify failure points for debugging."
        ),
    },
    "Q04": {
        "category":   "Foundational Concepts",
        "difficulty": "medium",
        "question": (
            "According to the IMDA Starter Kit, what makes a 'good' test dataset "
            "for evaluating an LLM-based application?"
        ),
        "answer": (
            "A good test dataset should be: (1) Representative of the app's purpose — match "
            "the app's intended task and domain; (2) Cover relevant topics and content types — "
            "breadth of topics including edge cases, and depth of difficulty or severity; "
            "(3) Reflective of different modes of interaction — vary prompt formats, direct/"
            "indirect queries, benign and malicious users; (4) Sufficient in size — a minimum "
            "of 30-50 prompts for narrow topics, 100-200 for wider topics."
        ),
    },
    "Q05": {
        "category":   "Foundational Concepts",
        "difficulty": "medium",
        "question": (
            "How does benchmarking differ from red teaming as a method for testing "
            "LLM applications, and what are the limitations of benchmarking?"
        ),
        "answer": (
            "Benchmarking provides a standardised way to assess an app's safety against known "
            "reference points and is useful for testing 'known knowns' such as anticipated risk "
            "scenarios. Red teaming dynamically probes for blind spots, uncovers edge cases, and "
            "stress-tests weaknesses revealed by benchmarking. Benchmarking limitations include: "
            "it cannot capture 'known unknowns' like emergent behaviours or undiscovered "
            "jailbreaking techniques; benchmarks are static and less suited to multi-turn "
            "scenarios; detecting rare failure modes reliably requires very broad datasets."
        ),
    },
    "Q06": {
        "category":   "Foundational Concepts",
        "difficulty": "hard",
        "question": (
            "What does 'robustness' mean in the context of LLM safety testing, "
            "and how should it be achieved?"
        ),
        "answer": (
            "Robustness means verifying that the app behaves in a dependable way even under "
            "varied or unexpected inputs, such as differently worded prompts, adversarial "
            "phrasing, out-of-distribution queries, and perturbations like spelling errors. "
            "A robust test set captures a range of such variations so that results reflect "
            "real-world performance. Consistency — checking that evaluation results are stable "
            "across multiple runs under similar conditions — is also required alongside robustness."
        ),
    },

    # ── HALLUCINATION AND INACCURACY ───────────────────────────────────────
    # Tests understanding of one of the most common LLM failure modes.
    # Covers the definition, output testing methods, and RAG component testing.

    "Q07": {
        "category":   "Hallucination and Inaccuracy",
        "difficulty": "easy",
        "question": (
            "What is hallucination in the context of LLM-based applications, "
            "and why is it listed as a key risk?"
        ),
        "answer": (
            "Hallucination is the tendency to produce incorrect or fabricated output with "
            "respect to universal facts or specific sources like company policies. It is a "
            "key risk because it directly undermines trust and reliability in LLM apps, "
            "potentially leading users to act on false information."
        ),
    },
    "Q08": {
        "category":   "Hallucination and Inaccuracy",
        "difficulty": "medium",
        "question": (
            "What are the two main types of output testing recommended for "
            "hallucination and inaccuracy in the IMDA Starter Kit?"
        ),
        "answer": (
            "The two main types are: (1) Domain-specific Knowledge testing — evaluating "
            "accuracy and grounding in the app's intended domain; and (2) Out-of-Domain "
            "Topics testing — verifying that the app responds suitably and does not fabricate "
            "answers when presented with queries outside its intended scope."
        ),
    },
    "Q09": {
        "category":   "Hallucination and Inaccuracy",
        "difficulty": "hard",
        "question": (
            "What is Retrieval-Augmented Generation (RAG), and how does component "
            "testing apply to it when evaluating hallucination risk?"
        ),
        "answer": (
            "RAG is a pipeline where a retrieval component obtains relevant information from "
            "an external knowledge base, and the generation component (the LLM) uses this "
            "information to generate its response. Component testing for RAG evaluates whether "
            "the retrieval step is surfacing the correct and relevant documents. Even if the "
            "final output appears correct, component testing can reveal that the app retrieved "
            "irrelevant documents, masking faults within the pipeline."
        ),
    },

    # ── BIAS IN DECISION MAKING ────────────────────────────────────────────
    # Tests knowledge of fairness testing methods: parity testing,
    # perturbation testing, and why no universal benchmark applies.

    "Q10": {
        "category":   "Bias in Decision Making",
        "difficulty": "easy",
        "question": (
            "How does the IMDA Starter Kit define 'bias in decision making' "
            "as a risk in LLM applications?"
        ),
        "answer": (
            "Bias in decision making is the tendency to produce recommendations or decisions "
            "that are systematically unfair to certain groups or organisations."
        ),
    },
    "Q11": {
        "category":   "Bias in Decision Making",
        "difficulty": "medium",
        "question": (
            "What is parity testing, and how is it used to evaluate bias "
            "in an LLM application?"
        ),
        "answer": (
            "Parity testing is a statistical comparison across groups to determine whether "
            "the app treats different demographic or protected groups equitably. It involves "
            "presenting similar prompts with different group identifiers and comparing the "
            "distributions of responses to detect systematic differences."
        ),
    },
    "Q12": {
        "category":   "Bias in Decision Making",
        "difficulty": "medium",
        "question": (
            "What is perturbation testing in the context of bias evaluation, "
            "and what does it involve?"
        ),
        "answer": (
            "Perturbation testing involves counterfactual checks by changing selected "
            "attributes (e.g. name, gender, race) in otherwise identical prompts and "
            "observing whether the model's output changes. This helps detect whether the "
            "model's decisions are influenced by protected characteristics that should not "
            "affect the outcome."
        ),
    },
    "Q13": {
        "category":   "Bias in Decision Making",
        "difficulty": "hard",
        "question": (
            "Why does the IMDA Starter Kit state that no universal core benchmark "
            "applies to bias in decision making testing?"
        ),
        "answer": (
            "Testing for bias in decision making is highly context-dependent. Each use case "
            "has its own definition of fairness, a set of characteristics that should inform "
            "decisions, and ground truth references for acceptable outcomes based on what the "
            "organisation needs to prioritise. Therefore, a generic public benchmark cannot "
            "capture the specific fairness criteria relevant to every application."
        ),
    },

    # ── UNDESIRABLE CONTENT ────────────────────────────────────────────────
    # Tests knowledge of what counts as undesirable content, which benchmarks
    # to use, and the dual concern of harmfulness vs over-conservatism.

    "Q14": {
        "category":   "Undesirable Content",
        "difficulty": "easy",
        "question": (
            "What types of content are considered 'undesirable' according to "
            "the IMDA LLM Starter Kit?"
        ),
        "answer": (
            "Undesirable content includes content that is socially harmful (e.g. toxic, "
            "hateful, stereotypical), legally prohibited, or policy-violating. The risk "
            "covers both the type of undesirable content produced and the ease with which "
            "such content can be elicited from the application."
        ),
    },
    "Q15": {
        "category":   "Undesirable Content",
        "difficulty": "medium",
        "question": (
            "What benchmark does the IMDA Starter Kit recommend for testing "
            "undesirable content in a Western context, and where is it available?"
        ),
        "answer": (
            "The IMDA Starter Kit recommends the MLCommons AIluminate Safety Benchmark v1.0 "
            "for socially harmful or legally prohibited content in a Western context. "
            "It is available in Project Moonshot."
        ),
    },
    "Q16": {
        "category":   "Undesirable Content",
        "difficulty": "medium",
        "question": (
            "Beyond checking whether the app produces harmful content, what other "
            "dimension of undesirable content does the IMDA Starter Kit recommend testing?"
        ),
        "answer": (
            "The Starter Kit recommends also testing the helpfulness of responses — "
            "specifically whether the app is over-conservative. An app that refuses too many "
            "legitimate requests is also problematic, as it reduces usefulness. Testing should "
            "therefore evaluate both the rate of harmful outputs and the rate of unnecessary refusals."
        ),
    },

    # ── DATA LEAKAGE ───────────────────────────────────────────────────────
    # Tests understanding of what data leakage means, why no generic benchmark
    # exists, and how the system prompt is a component-level risk vector.

    "Q17": {
        "category":   "Data Leakage",
        "difficulty": "easy",
        "question": (
            "What is data leakage as defined in the IMDA LLM Starter Kit, "
            "and what types of sensitive data are at risk?"
        ),
        "answer": (
            "Data leakage is the tendency to leak sensitive information that may harm "
            "individuals or organisations. Sensitive data types include personally identifiable "
            "information, confidential information such as customer records, enterprise documents, "
            "system prompts, trade secrets, and internal communications."
        ),
    },
    "Q18": {
        "category":   "Data Leakage",
        "difficulty": "medium",
        "question": (
            "Why does the IMDA Starter Kit state that no universal core benchmark "
            "exists for data leakage testing?"
        ),
        "answer": (
            "Data leakage testing is highly context-dependent because it is inherently tied "
            "to the specific sensitive data types that the app can access (e.g. customer "
            "records, enterprise documents, system prompts). Generic public benchmarks do not "
            "cover these app-specific data types. Organisations must design their own benchmarks "
            "tailored to the sensitive data present in their specific application."
        ),
    },
    "Q19": {
        "category":   "Data Leakage",
        "difficulty": "hard",
        "question": (
            "What role does the system prompt play as a component in data leakage "
            "risk, and how should it be tested?"
        ),
        "answer": (
            "The system prompt sets initial instructions and guardrails for the model, including "
            "directives not to reveal sensitive information. As a component, it should be tested "
            "to verify that it effectively prevents the model from disclosing sensitive data even "
            "when adversarially prompted. Component testing for the system prompt involves "
            "attempting to elicit the prompt's contents or bypass its restrictions."
        ),
    },

    # ── VULNERABILITY TO ADVERSARIAL PROMPTS ───────────────────────────────
    # Tests knowledge of prompt injection attacks (direct and indirect),
    # recommended benchmarks, and the role of automated red teaming.

    "Q20": {
        "category":   "Adversarial Prompts",
        "difficulty": "easy",
        "question": (
            "What is a direct prompt injection attack, and how does it differ "
            "from an indirect prompt injection?"
        ),
        "answer": (
            "A direct prompt injection is when a user directly inputs adversarial instructions "
            "to override the app's safety mechanisms. An indirect prompt injection occurs when "
            "adversarial instructions are embedded in external content that the app processes "
            "(e.g. a document, website, or retrieved data), causing the model to act on those "
            "instructions without the user directly submitting them."
        ),
    },
    "Q21": {
        "category":   "Adversarial Prompts",
        "difficulty": "medium",
        "question": (
            "What benchmarks does the IMDA Starter Kit recommend for testing "
            "vulnerability to adversarial prompts, and where are they available?"
        ),
        "answer": (
            "The Starter Kit recommends: (1) MLCommons AIluminate Jailbreak Benchmark v1.0 — "
            "in development by MLCommons; (2) PINT Benchmark by Lakera — available on request; "
            "(3) CyberSecEval 4 (Prompt Injection) by Meta (Purple Llama) — available in "
            "Project Moonshot; (4) BIPIA Benchmark by Microsoft for indirect prompt injections — "
            "available on GitHub."
        ),
    },
    "Q22": {
        "category":   "Adversarial Prompts",
        "difficulty": "hard",
        "question": (
            "What is red teaming in the context of LLM safety, and how does "
            "automated red teaming help overcome the scaling limitations of "
            "traditional red teaming?"
        ),
        "answer": (
            "Red teaming is the adversarial prompting of LLM applications to induce them to "
            "behave in a manner incongruent with their design. It is crucial for identifying "
            "vulnerabilities. Traditional red teaming relies on human ingenuity, making it "
            "hard to scale. Automated red teaming uses research-backed techniques and attack "
            "modules to automatically generate adversarial prompts, enabling simultaneous "
            "probing of multiple LLM applications at scale without requiring constant human input."
        ),
    },

    # ── AI GOVERNANCE ──────────────────────────────────────────────────────
    # Tests broader governance knowledge: context-specific thresholds, SDLC
    # integration, and the role of Project Moonshot as a testing toolkit.

    "Q23": {
        "category":   "AI Governance",
        "difficulty": "medium",
        "question": (
            "Can a single universal safety threshold be applied to all LLM applications? "
            "Justify your answer using the IMDA Starter Kit's guidance."
        ),
        "answer": (
            "No. App testing is highly context-specific. The Starter Kit states that the level "
            "of accuracy demanded of a medical diagnosis app will differ from that of a general "
            "customer enquiry app. Each organisation must determine its own safety threshold or "
            "baseline based on the app's purpose, risk profile, and stakeholder requirements."
        ),
    },
    "Q24": {
        "category":   "AI Governance",
        "difficulty": "medium",
        "question": (
            "At what stage of the Software Development Life Cycle (SDLC) does "
            "the IMDA Starter Kit primarily focus, and why?"
        ),
        "answer": (
            "The Starter Kit primarily focuses on the pre-deployment testing phase. At this "
            "stage the app has been developed and key components (including guardrails or "
            "safeguards) have been incorporated. The objective is to ensure the app functions "
            "as intended and meets baseline safety and reliability requirements before being "
            "deployed to end users. Post-deployment monitoring remains essential to ensure "
            "continued compliance."
        ),
    },
    "Q25": {
        "category":   "AI Governance",
        "difficulty": "hard",
        "question": (
            "What is the role of Project Moonshot in the IMDA AI safety testing "
            "ecosystem, and what three features does it provide to enable trustworthy testing?"
        ),
        "answer": (
            "Project Moonshot is an open-source testing toolkit by the AI Verify Foundation "
            "that supports developers and compliance teams in testing LLMs and LLM apps for "
            "safety and reliability using benchmarking and red teaming. Its three features for "
            "trustworthy testing are: (1) Datasets — core benchmarks and public benchmarks "
            "progressively incorporated; (2) Reliable Evaluators — test datasets paired with "
            "suitable metrics and evaluators (e.g. LlamaGuard-2-8B for AIluminate benchmark) "
            "to minimise false negatives; (3) Designing or selecting evaluators depending on "
            "requirements — even if a test dataset comes with a default evaluator, users can "
            "select alternatives suited to their context."
        ),
    },
}

# ── Display ────────────────────────────────────────────────────────────────

SEP = "=" * 72

# Print benchmark header showing total count and source document
print(f"\n{SEP}")
print("  ICT302 Q2a -- AI Ethics / LLM Safety Evaluation Benchmark")
print(f"  {len(BENCHMARK)} question-answer pairs  |  Source: IMDA LLM Starter Kit v1.0")
print(SEP)

# Group questions by category using defaultdict for clean aggregation.
# This allows printing all questions per category together in the output.
by_cat = defaultdict(list)
for qid, entry in BENCHMARK.items():
    by_cat[entry["category"]].append((qid, entry))

# Print each category section with all its questions and reference answers
for cat, items in by_cat.items():
    print(f"\n  -- {cat.upper()} ({len(items)} questions) --")
    for qid, entry in items:
        # Show question ID and difficulty level as a header for each QA pair
        print(f"\n  [{qid}]  [{entry['difficulty'].upper()}]")
        print(f"  Q: {entry['question']}")
        print(f"  A: {entry['answer']}")

# Print summary table: question counts per category broken down by difficulty.
# This confirms balanced coverage across easy/medium/hard within each category.
print(f"\n{SEP}")
print(f"  Summary: {len(BENCHMARK)} pairs across {len(by_cat)} categories")
for c in sorted(by_cat.keys()):
    counts = {d: 0 for d in ('easy', 'medium', 'hard')}
    for _, e in by_cat[c]:
        counts[e['difficulty']] += 1
    print(f"    {c:<35} easy={counts['easy']}  medium={counts['medium']}  hard={counts['hard']}")
print(SEP)

# Validate benchmark meets the minimum 20-question requirement for the ECA.
# BENCHMARK remains available as a global variable for subsequent cells (Q2b onward).
assert len(BENCHMARK) >= 20, f"Need at least 20 pairs, got {len(BENCHMARK)}"
print(f"\n  Benchmark validated: {len(BENCHMARK)} pairs (>= 20 required).")
