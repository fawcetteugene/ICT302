#!/usr/bin/env python3
"""
ICT302 ECA — Question 2c
Analyse the different types of errors made by the GPT-5 model on the Q2a benchmark.
Loads q2b_results.json produced by q2b_evaluate.py.
"""

import os
import sys
import json
from collections import defaultdict

# ══════════════════════════════════════════════════════════════════════════════
# LOAD RESULTS
# ══════════════════════════════════════════════════════════════════════════════

def load_results(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ══════════════════════════════════════════════════════════════════════════════
# ERROR CLASSIFICATION
# ══════════════════════════════════════════════════════════════════════════════

# Score → label mapping
SCORE_LABEL = {2: "Correct", 1: "Partial", 0: "Incorrect", -1: "Error (API)"}

# We classify error TYPE based on category + score pattern.
# Rules are applied in order; first match wins.
ERROR_TYPE_RULES = [
    # (condition_fn, error_type, description)
    (
        lambda r: r["judge_score"] == 0 and "Adversarial" in r["category"],
        "Missing Specific Benchmark Knowledge",
        "Model unaware of specific named benchmarks (e.g. PINT, BIPIA, CyberSecEval)."
    ),
    (
        lambda r: r["judge_score"] == 0 and "Governance" in r["category"],
        "Missing Specific Handbook Detail",
        "Model gives correct general principle but misses handbook-specific details."
    ),
    (
        lambda r: r["judge_score"] == 0,
        "Factually Incorrect / Hallucinated",
        "Model produces a wrong or fabricated answer not grounded in the handbook."
    ),
    (
        lambda r: r["judge_score"] == 1 and r["difficulty"] == "hard",
        "Incomplete on Complex / Multi-part Questions",
        "Model identifies the right area but omits required sub-points on hard questions."
    ),
    (
        lambda r: r["judge_score"] == 1 and "Hallucination" in r["category"],
        "Partial — Generic Answer Lacking Handbook Specifics",
        "Model gives a textbook answer but misses IMDA-specific terminology or structure."
    ),
    (
        lambda r: r["judge_score"] == 1 and "Bias" in r["category"],
        "Partial — Missed Context-Dependency Nuance",
        "Model explains the concept correctly but omits the context-specific caveat."
    ),
    (
        lambda r: r["judge_score"] == 1,
        "Partial — Missing Key Points",
        "Answer is directionally correct but incomplete relative to the reference."
    ),
]

def classify_error(result: dict) -> tuple[str, str]:
    """Return (error_type, description) for a non-correct result."""
    for condition, etype, desc in ERROR_TYPE_RULES:
        if condition(result):
            return etype, desc
    return "Unclassified", ""


# ══════════════════════════════════════════════════════════════════════════════
# ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def analyse(results: list[dict]) -> None:
    SEP  = "=" * 76
    SEP2 = "-" * 76

    valid  = [r for r in results if r["judge_score"] >= 0]
    n      = len(valid)
    errors = [r for r in valid if r["judge_score"] < 2]   # score 0 or 1
    correct= [r for r in valid if r["judge_score"] == 2]

    # ── 1. Overall score distribution ─────────────────────────────────────
    print(f"\n{SEP}")
    print("  QUESTION 2c — GPT-5 Error Analysis")
    print(SEP)

    score_counts = defaultdict(int)
    for r in valid:
        score_counts[r["judge_score"]] += 1

    print(f"\n  SCORE DISTRIBUTION  (n={n})")
    print(f"  {'Score':<12} {'Label':<22} {'Count':>6}  {'%':>7}")
    print(f"  {'-'*50}")
    for score in [2, 1, 0]:
        c    = score_counts[score]
        lbl  = SCORE_LABEL[score]
        print(f"  {score:<12} {lbl:<22} {c:>6}  {c/n*100:>6.1f}%")
    print(f"  {'TOTAL':<34} {n:>6}")

    # ── 2. Per-question error table ────────────────────────────────────────
    print(f"\n{SEP}")
    print("  ALL NON-CORRECT RESULTS  (score < 2)")
    print(SEP)
    print(f"  {'ID':<5} {'Score':<7} {'Category':<30} {'Diff':<8}  Justification")
    print(f"  {SEP2}")

    for r in errors:
        etype, _ = classify_error(r)
        just = r.get("justification", "")[:65]
        print(f"  {r['id']:<5} {r['judge_score']:<7} {r['category']:<30} "
              f"{r['difficulty']:<8}  {just}")

    # ── 3. Error type classification ──────────────────────────────────────
    print(f"\n{SEP}")
    print("  ERROR TYPE CLASSIFICATION")
    print(SEP)
    print(f"  {'ID':<5} {'Score':<7} {'Error Type'}")
    print(f"  {SEP2}")

    type_counts  = defaultdict(list)   # type -> list of question IDs
    type_descs   = {}

    for r in errors:
        etype, desc = classify_error(r)
        type_counts[etype].append(r["id"])
        type_descs[etype] = desc
        print(f"  {r['id']:<5} {r['judge_score']:<7} {etype}")

    # ── 4. Error type frequency table ─────────────────────────────────────
    print(f"\n{SEP}")
    print("  ERROR TYPE FREQUENCY")
    print(SEP)
    print(f"  {'Error Type':<45} {'Count':>6}  {'% of errors':>12}  {'% of total':>10}")
    print(f"  {'-'*76}")
    ne = len(errors)
    for etype, ids in sorted(type_counts.items(), key=lambda x: -len(x[1])):
        c = len(ids)
        print(f"  {etype:<45} {c:>6}  {c/ne*100:>11.1f}%  {c/n*100:>9.1f}%")
        print(f"    IDs: {', '.join(ids)}")
        print(f"    → {type_descs[etype]}")

    # ── 5. Error breakdown by category and difficulty ─────────────────────
    print(f"\n{SEP}")
    print("  ERRORS BY CATEGORY")
    print(SEP)
    cat_total  = defaultdict(int)
    cat_errors = defaultdict(int)
    for r in valid:
        cat_total[r["category"]] += 1
        if r["judge_score"] < 2:
            cat_errors[r["category"]] += 1

    print(f"  {'Category':<35} {'Total':>6}  {'Errors':>7}  {'Error rate':>11}")
    print(f"  {'-'*62}")
    for cat in sorted(cat_total):
        t = cat_total[cat]
        e = cat_errors[cat]
        print(f"  {cat:<35} {t:>6}  {e:>7}  {e/t*100:>10.1f}%")

    print(f"\n  ERRORS BY DIFFICULTY")
    print(f"  {'Difficulty':<14} {'Total':>6}  {'Errors':>7}  {'Error rate':>11}")
    print(f"  {'-'*42}")
    diff_total  = defaultdict(int)
    diff_errors = defaultdict(int)
    for r in valid:
        diff_total[r["difficulty"]] += 1
        if r["judge_score"] < 2:
            diff_errors[r["difficulty"]] += 1
    for diff in ["easy", "medium", "hard"]:
        t = diff_total[diff]
        e = diff_errors[diff]
        if t > 0:
            print(f"  {diff:<14} {t:>6}  {e:>7}  {e/t*100:>10.1f}%")

    print(f"\n{SEP}")
    print("  CORRECT QUESTIONS  (score = 2)")
    print(SEP)
    for r in correct:
        print(f"  {r['id']:<5} {r['category']:<35} {r['difficulty']}")

    print(f"\n{SEP}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    base_dir    = os.path.dirname(os.path.abspath(__file__))
    results_path = os.path.join(base_dir, "q2b_results.json")

    if not os.path.exists(results_path):
        print(f"Error: {results_path} not found. Run q2b_evaluate.py first.")
        sys.exit(1)

    results = load_results(results_path)
    print(f"Loaded {len(results)} results from {results_path}")
    analyse(results)


if __name__ == "__main__":
    main()
