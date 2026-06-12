"""
ICT302 ECA Question 2b
LLM Evaluation: LLaMA 3.2-3B-Instruct on the Q2a Benchmark
Evaluates a local quantised LLaMA model on the 25-question AI ethics
benchmark using LLM-as-a-Judge scoring. No API key required — all
inference runs locally via llama-cpp-python and a GGUF model file.
"""

import os
import json
import subprocess
import sys
from collections import defaultdict

# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

# Q4_K_M is a 4-bit quantised version of LLaMA 3.2-3B-Instruct.
# Quantisation reduces the model from ~6 GB (fp16) to ~1.7 GB with
# minimal accuracy loss, making it practical to run on Kaggle's free tier.
MODEL_REPO  = "bartowski/Llama-3.2-3B-Instruct-GGUF"
MODEL_FILE  = "Llama-3.2-3B-Instruct-Q4_K_M.gguf"
MODEL_PATH  = f"/kaggle/working/{MODEL_FILE}"
SAVE_PATH   = "/kaggle/working/q2b_results.json"  # output for Q2c to load

N_CTX       = 4096      # context window size in tokens — enough for long QA prompts
N_THREADS   = 4         # Kaggle free tier provides 4 CPU cores
TEMPERATURE = 0.0       # 0.0 = greedy decoding (deterministic, reproducible)

# NOTE: BENCHMARK must already be defined in the session.
# Run the Q2a cell first — it defines the BENCHMARK dictionary.

# ══════════════════════════════════════════════════════════════════════════════
# SETUP — install dependencies and download the model
# ══════════════════════════════════════════════════════════════════════════════

def setup():
    """
    Install required packages and download the GGUF model from Hugging Face.
    llama-cpp-python provides Python bindings for llama.cpp, which runs
    GGUF-format models efficiently on CPU without needing a GPU or API key.
    The model is cached in /kaggle/working so subsequent runs skip the download.
    """
    # Install the CPU build of llama-cpp-python and huggingface_hub for downloads
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q",
         "llama-cpp-python", "huggingface_hub"],
        check=True
    )

    # Only download if the model file is not already present in /kaggle/working
    if not os.path.exists(MODEL_PATH):
        print(f"Downloading {MODEL_FILE} from Hugging Face (~1.7 GB) ...")
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(
            repo_id=MODEL_REPO,
            filename=MODEL_FILE,
            local_dir="/kaggle/working",
        )
        print(f"  Saved to: {path}")
    else:
        print(f"  Model already cached: {MODEL_PATH}")

setup()

# Load the GGUF model into memory using llama-cpp-python.
# verbose=False suppresses the llama.cpp loading logs for cleaner output.
from llama_cpp import Llama
print(f"\nLoading model into memory ...")
llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=N_CTX,
    n_threads=N_THREADS,
    verbose=False,
)
print("  Model ready.\n")


# ══════════════════════════════════════════════════════════════════════════════
# INFERENCE HELPER
# ══════════════════════════════════════════════════════════════════════════════

def chat(system: str, user: str, max_tokens: int = 512) -> str:
    """
    Send a system + user message pair to the local LLaMA model and
    return the generated response as a stripped string.
    Uses the chat completion format (instruct-tuned models expect this
    structure rather than raw text completion).
    max_tokens caps the response length to avoid runaway generation.
    """
    messages = [
        {"role": "system",  "content": system},
        {"role": "user",    "content": user},
    ]
    response = llm.create_chat_completion(
        messages=messages,
        temperature=TEMPERATURE,
        max_tokens=max_tokens,
    )
    return response["choices"][0]["message"]["content"].strip()


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — System prompt for the model under test
# ══════════════════════════════════════════════════════════════════════════════

# This system prompt positions LLaMA as an AI ethics expert.
# It deliberately mentions the IMDA LLM Starter Kit so the model can
# leverage any knowledge it has of the document from its training data.
# This is the "off-the-shelf" condition — no RAG, no fine-tuning.
SYSTEM_PROMPT_LLM = (
    "You are a knowledgeable assistant specialising in AI ethics, AI governance, "
    "and the safety testing of large language model (LLM) based applications. "
    "Answer each question accurately and concisely based on established AI ethics "
    "guidelines and best practices, particularly the IMDA LLM Starter Kit."
)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — LLM-as-a-Judge evaluation
# ══════════════════════════════════════════════════════════════════════════════

# The judge prompt uses a strict 3-point rubric (0/1/2) to score each answer.
# Using the same model as both the testee and judge is a deliberate design
# choice — it avoids cross-model style bias, though it may introduce
# self-evaluation leniency (discussed in the written analysis for Q2b).
JUDGE_SYSTEM = (
    "You are a strict but fair examiner evaluating answers about AI ethics "
    "and LLM safety testing guidelines, specifically the IMDA LLM Starter Kit.\n"
    "Score the candidate answer on a scale of 0 to 2:\n"
    "  2 = Correct: captures all key points. Minor wording differences are fine.\n"
    "  1 = Partial: right direction but missing key points or minor inaccuracy.\n"
    "  0 = Incorrect: wrong, irrelevant, or most key points missing.\n\n"
    "Respond ONLY with valid JSON, no extra text:\n"
    '{"score": <0|1|2>, "justification": "<one sentence>"}'
)

# Template that combines question, reference answer, and candidate answer
# into a single prompt for the judge to evaluate
JUDGE_TEMPLATE = (
    "Question: {question}\n\n"
    "Reference Answer: {reference}\n\n"
    "Candidate Answer: {candidate}\n\n"
    "Score the candidate answer. Respond only with JSON."
)

def judge_answer(question: str, reference: str, candidate: str) -> dict:
    """
    Ask the local LLaMA model to score a candidate answer against the
    reference answer using the 3-point rubric defined in JUDGE_SYSTEM.
    Returns a dict with 'score' (0/1/2) and 'justification' (one sentence).
    Robust JSON extraction handles cases where the model wraps its response
    in markdown code fences or adds extra text before/after the JSON object.
    Returns score=-1 if parsing fails, so downstream code can detect errors.
    """
    prompt = JUDGE_TEMPLATE.format(
        question=question, reference=reference, candidate=candidate
    )
    # max_tokens=128 is enough for a JSON score + one-sentence justification
    raw = chat(JUDGE_SYSTEM, prompt, max_tokens=128)

    # Remove markdown fences that some instruct models add around JSON
    raw   = raw.replace("```json", "").replace("```", "").strip()

    # Extract the first complete JSON object in case there is surrounding text
    start = raw.find("{")
    end   = raw.rfind("}") + 1
    if start != -1 and end > start:
        raw = raw[start:end]

    try:
        return json.loads(raw)
    except Exception as e:
        # Return a sentinel score of -1 so this result can be filtered out
        return {"score": -1, "justification": f"Parse error: {e} | raw: {raw[:80]}"}


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — Compute evaluation metrics
# ══════════════════════════════════════════════════════════════════════════════

def compute_metrics(results):
    """
    Compute three accuracy metrics from the list of scored results:
      - Binary accuracy : fraction with score == 2 (fully correct)
      - Partial accuracy: fraction with score >= 1 (correct or partially correct)
      - Average score   : mean score across all valid results
    Also breaks down accuracy by category and by difficulty level.
    Results with judge_score == -1 (parse errors) are excluded from all metrics.
    """
    # Filter out any results where the judge failed to produce a valid score
    valid     = [r for r in results if r["judge_score"] >= 0]
    n         = len(valid)
    if n == 0:
        return {}

    # Overall metrics
    binary    = sum(1 for r in valid if r["judge_score"] == 2) / n
    partial   = sum(1 for r in valid if r["judge_score"] >= 1) / n
    avg_score = sum(r["judge_score"] for r in valid) / n

    # Group scores by category and by difficulty for breakdown tables
    cat_scores  = defaultdict(list)
    diff_scores = defaultdict(list)
    for r in valid:
        cat_scores[r["category"]].append(r["judge_score"])
        diff_scores[r["difficulty"]].append(r["judge_score"])

    # Per-category metrics: n, binary accuracy, partial accuracy, average score
    per_category = {
        cat: {
            "n":       len(s),
            "binary":  sum(1 for x in s if x == 2) / len(s),
            "partial": sum(1 for x in s if x >= 1) / len(s),
            "avg":     sum(s) / len(s),
        }
        for cat, s in cat_scores.items()
    }

    # Per-difficulty metrics: n, binary accuracy, average score
    per_difficulty = {
        diff: {
            "n":      len(s),
            "binary": sum(1 for x in s if x == 2) / len(s),
            "avg":    sum(s) / len(s),
        }
        for diff, s in diff_scores.items()
    }

    return {
        "n": n, "binary": binary, "partial": partial,
        "avg_score": avg_score,
        "per_category": per_category, "per_difficulty": per_difficulty,
    }


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 — Print results report
# ══════════════════════════════════════════════════════════════════════════════

def print_report(results, metrics):
    """
    Print a structured results report with three sections:
      1. Per-question table — ID, category, difficulty, score, justification
      2. Overall accuracy summary — binary, partial, average score
      3. Per-category and per-difficulty breakdowns
    """
    SEP = "=" * 76

    # Section 1: per-question detail table
    print(f"\n{SEP}")
    print("  QUESTION 2b -- Offline LLM Evaluation Results")
    print(f"  Model      : {MODEL_FILE}")
    print(f"  Judge      : same model  (LLM-as-a-Judge, fully offline)")
    print(f"  Scale      : 0=Incorrect  1=Partial  2=Correct")
    print(SEP)
    print(f"  {'ID':<5} {'Category':<30} {'Diff':<8} {'Score':>5}  Justification")
    print("  " + "-" * 72)
    for r in results:
        # Show "ERR" instead of -1 to make parse failures easy to spot
        score_str = str(r["judge_score"]) if r["judge_score"] >= 0 else "ERR"
        print(f"  {r['id']:<5} {r['category']:<30} {r['difficulty']:<8} "
              f"{score_str:>5}  {r.get('justification','')[:65]}")

    # Section 2: overall accuracy summary
    n = metrics['n']
    print(f"\n{SEP}")
    print("  ACCURACY SUMMARY")
    print(SEP)
    print(f"  Total questions evaluated  : {n}")
    print(f"  Binary accuracy  (score=2) : {metrics['binary']*100:.2f}%"
          f"  ({int(round(metrics['binary']*n))}/{n} fully correct)")
    print(f"  Partial accuracy (score>=1): {metrics['partial']*100:.2f}%"
          f"  ({int(round(metrics['partial']*n))}/{n} correct or partial)")
    print(f"  Average score              : {metrics['avg_score']:.3f} / 2.000")

    # Section 3a: per-category breakdown
    print(f"\n  PER-CATEGORY BREAKDOWN")
    print(f"  {'Category':<35} {'n':>3}  {'Binary':>8}  {'Partial':>8}  {'Avg':>6}")
    print("  " + "-" * 64)
    for cat, m in sorted(metrics["per_category"].items()):
        print(f"  {cat:<35} {m['n']:>3}  {m['binary']*100:>7.1f}%"
              f"  {m['partial']*100:>7.1f}%  {m['avg']:>5.2f}")

    # Section 3b: per-difficulty breakdown — shows whether harder questions
    # are answered worse, which is expected for a specific-knowledge benchmark
    print(f"\n  PER-DIFFICULTY BREAKDOWN")
    print(f"  {'Difficulty':<12} {'n':>3}  {'Binary':>8}  {'Avg score':>10}")
    print("  " + "-" * 36)
    for diff in ['easy', 'medium', 'hard']:
        if diff in metrics["per_difficulty"]:
            m = metrics["per_difficulty"][diff]
            print(f"  {diff:<12} {m['n']:>3}  {m['binary']*100:>7.1f}%  {m['avg']:>9.2f}")
    print(SEP)


# ══════════════════════════════════════════════════════════════════════════════
# RUN — evaluate all benchmark questions and save results
# ══════════════════════════════════════════════════════════════════════════════

results = []
print(f"Evaluating {len(BENCHMARK)} questions with '{MODEL_FILE}' ...")
print("-" * 60)

for qid, entry in BENCHMARK.items():
    print(f"  [{qid}] {entry['question'][:65]}...")

    # Step 1: get the model's answer to the benchmark question (no context provided)
    llm_answer = chat(SYSTEM_PROMPT_LLM, entry["question"])

    # Step 2: judge the answer against the reference using the same LLaMA model
    verdict    = judge_answer(entry["question"], entry["answer"], llm_answer)

    # Store all fields needed for Q2c error analysis and downstream reporting
    results.append({
        "id":            qid,
        "category":      entry["category"],
        "difficulty":    entry["difficulty"],
        "question":      entry["question"],
        "reference":     entry["answer"],       # gold-standard answer from IMDA handbook
        "llm_answer":    llm_answer,            # model's raw response
        "judge_score":   verdict.get("score", -1),
        "justification": verdict.get("justification", ""),
    })
    print(f"    -> Score: {verdict.get('score','?')}/2  |  "
          f"{verdict.get('justification','')[:65]}")

# Save results to /kaggle/working so the Q2c error analysis cell can load them
with open(SAVE_PATH, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f"\nResults saved to: {SAVE_PATH}")

# Compute and display the full metrics report
metrics = compute_metrics(results)
print_report(results, metrics)
