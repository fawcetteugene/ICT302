#!/usr/bin/env python3
"""
ICT302 ECA — Question 3a
Implement and compare two RAG methods on the Q2a benchmark:

  Method 1 — Baseline RAG (as taught in class)
             Naive retrieval: embed the raw question, cosine-search the
             chunk store, prepend top-k chunks to the prompt.

  Method 2 — Improved RAG: HyDE (Hypothetical Document Embeddings)
             Generate a hypothetical answer first, embed THAT instead of
             the raw question, then retrieve. Reduces the query-document
             embedding gap for factual QA.

Source document: IMDA LLM Starter Kit (downloaded as PDF and chunked).

Requirements:
    pip install openai numpy PyPDF2
    export OPENAI_API_KEY="sk-..."

Place the following files next to this script:
    large-language-model-starter-kit.pdf   ← IMDA handbook
    q2a_benchmark.py                       ← benchmark from Q2a
    q2b_results.json                       ← baseline GPT-5 results from Q2b
"""

import os
import sys
import json
import time
import math
import re
from collections import defaultdict

import numpy as np

try:
    from openai import OpenAI
except ImportError:
    print("Run:  pip install openai")
    sys.exit(1)

try:
    import PyPDF2
except ImportError:
    print("Run:  pip install PyPDF2")
    sys.exit(1)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q2a_benchmark import BENCHMARK

# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

GPT5_MODEL     = "gpt-4.1"
EMBED_MODEL    = "text-embedding-3-small"
JUDGE_MODEL    = "gpt-4.1"
TEMPERATURE    = 0.0
CHUNK_SIZE     = 400        # words per chunk
CHUNK_OVERLAP  = 80         # word overlap between consecutive chunks
TOP_K          = 5          # chunks to retrieve per query
RETRY_DELAY    = 2
PDF_PATH       = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "large-language-model-starter-kit.pdf")
CACHE_PATH     = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "q3a_chunk_cache.json")

# ══════════════════════════════════════════════════════════════════════════════
# 1.  DOCUMENT LOADING & CHUNKING
# ══════════════════════════════════════════════════════════════════════════════

def load_pdf_text(path: str) -> str:
    """Extract all text from a PDF file."""
    text_parts = []
    with open(path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            t = page.extract_text()
            if t:
                text_parts.append(t)
    return "\n".join(text_parts)


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Split text into overlapping word-based chunks.
    This is the standard sliding-window chunking strategy taught in class.
    """
    words  = text.split()
    chunks = []
    start  = 0
    while start < len(words):
        end   = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        if end == len(words):
            break
        start += chunk_size - overlap
    return chunks


# ══════════════════════════════════════════════════════════════════════════════
# 2.  EMBEDDINGS
# ══════════════════════════════════════════════════════════════════════════════

def embed_texts(client: OpenAI, texts: list[str], batch_size: int = 64) -> np.ndarray:
    """Embed a list of strings, return (N, D) float32 array."""
    all_vecs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i: i + batch_size]
        for attempt in range(3):
            try:
                resp = client.embeddings.create(model=EMBED_MODEL, input=batch)
                vecs = [item.embedding for item in resp.data]
                all_vecs.extend(vecs)
                break
            except Exception as e:
                if attempt < 2:
                    time.sleep(RETRY_DELAY)
                else:
                    raise e
    matrix = np.array(all_vecs, dtype=np.float32)
    # L2-normalise for cosine similarity via dot product
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return matrix / norms


def embed_single(client: OpenAI, text: str) -> np.ndarray:
    vec = embed_texts(client, [text])[0]
    return vec


# ══════════════════════════════════════════════════════════════════════════════
# 3.  VECTOR STORE  (in-memory, with disk cache)
# ══════════════════════════════════════════════════════════════════════════════

def build_or_load_store(client: OpenAI, chunks: list[str]) -> np.ndarray:
    """Build chunk embeddings, or load from cache if available."""
    if os.path.exists(CACHE_PATH):
        print("  Loading chunk embeddings from cache ...")
        with open(CACHE_PATH) as f:
            cached = json.load(f)
        if cached.get("n_chunks") == len(chunks):
            return np.array(cached["embeddings"], dtype=np.float32)
        print("  Cache mismatch — rebuilding ...")

    print(f"  Embedding {len(chunks)} chunks (this may take a minute) ...")
    matrix = embed_texts(client, chunks)
    cache  = {"n_chunks": len(chunks), "embeddings": matrix.tolist()}
    with open(CACHE_PATH, "w") as f:
        json.dump(cache, f)
    print(f"  Saved to {CACHE_PATH}")
    return matrix


def retrieve(query_vec: np.ndarray, store: np.ndarray,
             chunks: list[str], top_k: int) -> list[str]:
    """Cosine similarity retrieval — returns top_k chunk texts."""
    scores  = store @ query_vec                 # dot product on unit vectors
    indices = np.argsort(scores)[::-1][:top_k]
    return [chunks[i] for i in indices]


# ══════════════════════════════════════════════════════════════════════════════
# 4.  METHOD 1 — BASELINE RAG  (taught in class)
# ══════════════════════════════════════════════════════════════════════════════

RAG_SYSTEM = (
    "You are an expert assistant on AI ethics and LLM safety testing, "
    "specifically the IMDA LLM Starter Kit. "
    "Answer the question using ONLY the provided context. "
    "If the context does not contain the answer, say 'I don't know'."
)

def baseline_rag_answer(client: OpenAI, question: str,
                        store: np.ndarray, chunks: list[str]) -> str:
    """
    Baseline RAG:
      1. Embed the raw question.
      2. Retrieve top-k chunks by cosine similarity.
      3. Prepend chunks as context and call GPT-5.
    """
    q_vec   = embed_single(client, question)
    context = retrieve(q_vec, store, chunks, TOP_K)
    ctx_str = "\n\n---\n\n".join(context)
    prompt  = f"Context:\n{ctx_str}\n\nQuestion: {question}"

    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=GPT5_MODEL,
                temperature=TEMPERATURE,
                messages=[
                    {"role": "system", "content": RAG_SYSTEM},
                    {"role": "user",   "content": prompt},
                ],
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            if attempt < 2:
                time.sleep(RETRY_DELAY)
            else:
                return f"ERROR: {e}"


# ══════════════════════════════════════════════════════════════════════════════
# 5.  METHOD 2 — IMPROVED RAG: HyDE
#     Hypothetical Document Embeddings (Gao et al., 2022)
#     Instead of embedding the question, generate a hypothetical answer and
#     embed THAT — bridging the asymmetry between short queries and long docs.
# ══════════════════════════════════════════════════════════════════════════════

HYDE_GEN_SYSTEM = (
    "You are an AI safety expert. Given a question about the IMDA LLM Starter Kit, "
    "write a concise 2–3 sentence hypothetical answer as if it were extracted from "
    "the handbook. Do NOT say you are guessing — just write the hypothetical passage."
)

def hyde_rag_answer(client: OpenAI, question: str,
                    store: np.ndarray, chunks: list[str]) -> str:
    """
    HyDE RAG:
      1. Generate a hypothetical answer to the question (LLM call).
      2. Embed the hypothetical answer (not the raw question).
      3. Retrieve top-k chunks by cosine similarity to the hypothetical answer.
      4. Prepend retrieved chunks as context and call GPT-5 for the final answer.
    """
    # Step 1: Generate hypothetical answer
    for attempt in range(3):
        try:
            hyp_resp = client.chat.completions.create(
                model=GPT5_MODEL,
                temperature=0.3,        # slight randomness for diversity
                messages=[
                    {"role": "system", "content": HYDE_GEN_SYSTEM},
                    {"role": "user",   "content": question},
                ],
            )
            hypothetical = hyp_resp.choices[0].message.content.strip()
            break
        except Exception as e:
            if attempt < 2:
                time.sleep(RETRY_DELAY)
            else:
                return f"ERROR (HyDE gen): {e}"

    # Step 2: Embed the hypothetical answer
    hyp_vec = embed_single(client, hypothetical)

    # Step 3: Retrieve using hypothetical embedding
    context = retrieve(hyp_vec, store, chunks, TOP_K)
    ctx_str = "\n\n---\n\n".join(context)

    # Step 4: Generate final answer with retrieved context
    prompt = f"Context:\n{ctx_str}\n\nQuestion: {question}"
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=GPT5_MODEL,
                temperature=TEMPERATURE,
                messages=[
                    {"role": "system", "content": RAG_SYSTEM},
                    {"role": "user",   "content": prompt},
                ],
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            if attempt < 2:
                time.sleep(RETRY_DELAY)
            else:
                return f"ERROR (HyDE gen): {e}"


# ══════════════════════════════════════════════════════════════════════════════
# 6.  LLM-AS-A-JUDGE  (reused from Q2b)
# ══════════════════════════════════════════════════════════════════════════════

JUDGE_SYSTEM = (
    "You are a strict but fair examiner evaluating answers about AI ethics "
    "and LLM safety testing guidelines, specifically the IMDA LLM Starter Kit. "
    "You will be given a question, a reference answer (gold standard), and a "
    "candidate answer. Score the candidate answer on a scale of 0 to 2:\n\n"
    "  2 = Correct: The candidate answer captures all key points from the "
    "reference answer. Minor wording differences are acceptable.\n"
    "  1 = Partial: The candidate answer is on the right track but is missing "
    "one or more important key points from the reference answer, or contains "
    "a minor factual inaccuracy alongside correct information.\n"
    "  0 = Incorrect: The candidate answer is wrong, irrelevant, or missing "
    "most key points from the reference answer.\n\n"
    "Respond ONLY with valid JSON in this exact format (no extra text):\n"
    '{"score": <0|1|2>, "justification": "<one sentence>"}'
)

def judge_answer(client: OpenAI, question: str,
                 reference: str, candidate: str) -> dict:
    prompt = (
        f"Question: {question}\n\n"
        f"Reference Answer: {reference}\n\n"
        f"Candidate Answer: {candidate}\n\n"
        "Score the candidate answer."
    )
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=JUDGE_MODEL,
                temperature=0.0,
                messages=[
                    {"role": "system", "content": JUDGE_SYSTEM},
                    {"role": "user",   "content": prompt},
                ],
            )
            raw = resp.choices[0].message.content.strip()
            raw = raw.replace("```json", "").replace("```", "").strip()
            return json.loads(raw)
        except Exception as e:
            if attempt < 2:
                time.sleep(RETRY_DELAY)
            else:
                return {"score": -1, "justification": f"Judge error: {e}"}


# ══════════════════════════════════════════════════════════════════════════════
# 7.  METRICS
# ══════════════════════════════════════════════════════════════════════════════

def compute_metrics(results: list[dict]) -> dict:
    valid = [r for r in results if r["score"] >= 0]
    n     = len(valid)
    if n == 0:
        return {}
    binary    = sum(1 for r in valid if r["score"] == 2) / n
    partial   = sum(1 for r in valid if r["score"] >= 1) / n
    avg_score = sum(r["score"] for r in valid) / n

    cat_scores  = defaultdict(list)
    diff_scores = defaultdict(list)
    for r in valid:
        cat_scores[r["category"]].append(r["score"])
        diff_scores[r["difficulty"]].append(r["score"])

    per_cat  = {c: {"n": len(s), "binary": sum(1 for x in s if x==2)/len(s),
                    "avg": sum(s)/len(s)}
                for c, s in cat_scores.items()}
    per_diff = {d: {"n": len(s), "binary": sum(1 for x in s if x==2)/len(s)}
                for d, s in diff_scores.items()}

    return {"n": n, "binary": binary, "partial": partial,
            "avg_score": avg_score,
            "per_category": per_cat, "per_difficulty": per_diff}


# ══════════════════════════════════════════════════════════════════════════════
# 8.  REPORTING
# ══════════════════════════════════════════════════════════════════════════════

def print_report(baseline_results, baseline_metrics,
                 hyde_results,     hyde_metrics,
                 no_rag_metrics):
    SEP = "=" * 80

    # ── Per-question comparison table ─────────────────────────────────────
    print(f"\n{SEP}")
    print("  QUESTION 3a — RAG Method Comparison")
    print(f"  Methods: No-RAG (Q2b baseline) | Baseline RAG | Improved RAG (HyDE)")
    print(SEP)
    print(f"  {'ID':<5} {'Category':<30} {'Diff':<7}  {'No-RAG':>7}  "
          f"{'Base RAG':>9}  {'HyDE RAG':>9}")
    print("  " + "-" * 72)

    # Build lookup dicts
    base_lookup = {r["id"]: r["score"] for r in baseline_results}
    hyde_lookup = {r["id"]: r["score"] for r in hyde_results}
    norag_lookup = {}
    if no_rag_metrics:
        norag_lookup = {r["id"]: r.get("judge_score", -1)
                        for r in no_rag_metrics.get("raw", [])}

    for qid, entry in BENCHMARK.items():
        b  = base_lookup.get(qid, "?")
        h  = hyde_lookup.get(qid, "?")
        nr = norag_lookup.get(qid, "?")
        print(f"  {qid:<5} {entry['category']:<30} {entry['difficulty']:<7}  "
              f"{str(nr):>7}  {str(b):>9}  {str(h):>9}")

    # ── Summary metrics ───────────────────────────────────────────────────
    print(f"\n{SEP}")
    print("  SUMMARY METRICS")
    print(SEP)
    print(f"  {'Metric':<28} {'No-RAG':>10}  {'Baseline RAG':>13}  {'HyDE RAG':>10}")
    print("  " + "-" * 66)

    def fmt(m, key):
        return f"{m.get(key, 0)*100:.2f}%" if m else "N/A"

    nr = no_rag_metrics or {}
    print(f"  {'Binary accuracy (score=2)':<28} {fmt(nr,'binary'):>10}  "
          f"{fmt(baseline_metrics,'binary'):>13}  {fmt(hyde_metrics,'binary'):>10}")
    print(f"  {'Partial accuracy (score>=1)':<28} {fmt(nr,'partial'):>10}  "
          f"{fmt(baseline_metrics,'partial'):>13}  {fmt(hyde_metrics,'partial'):>10}")
    print(f"  {'Average score (/2)':<28} "
          f"{nr.get('avg_score',0):.3f}        "
          f"{baseline_metrics.get('avg_score',0):.3f}          "
          f"{hyde_metrics.get('avg_score',0):.3f}")

    # ── Per-category comparison ───────────────────────────────────────────
    print(f"\n{SEP}")
    print("  PER-CATEGORY BINARY ACCURACY")
    print(SEP)
    print(f"  {'Category':<35} {'No-RAG':>8}  {'Base RAG':>9}  {'HyDE RAG':>9}")
    print("  " + "-" * 65)

    all_cats = sorted(set(baseline_metrics.get("per_category", {})) |
                      set(hyde_metrics.get("per_category", {})))
    for cat in all_cats:
        b_acc  = baseline_metrics.get("per_category", {}).get(cat, {}).get("binary", 0)
        h_acc  = hyde_metrics.get("per_category", {}).get(cat, {}).get("binary", 0)
        nr_acc = nr.get("per_category", {}).get(cat, {}).get("binary", 0) if nr else 0
        print(f"  {cat:<35} {nr_acc*100:>7.1f}%  {b_acc*100:>8.1f}%  {h_acc*100:>8.1f}%")

    # ── Per-difficulty comparison ─────────────────────────────────────────
    print(f"\n  PER-DIFFICULTY BINARY ACCURACY")
    print(f"  {'Difficulty':<14} {'No-RAG':>8}  {'Base RAG':>9}  {'HyDE RAG':>9}")
    print("  " + "-" * 44)
    for diff in ["easy", "medium", "hard"]:
        b_acc  = baseline_metrics.get("per_difficulty", {}).get(diff, {}).get("binary", 0)
        h_acc  = hyde_metrics.get("per_difficulty", {}).get(diff, {}).get("binary", 0)
        nr_acc = nr.get("per_difficulty", {}).get(diff, {}).get("binary", 0) if nr else 0
        print(f"  {diff:<14} {nr_acc*100:>7.1f}%  {b_acc*100:>8.1f}%  {h_acc*100:>8.1f}%")

    print(f"\n{SEP}")


# ══════════════════════════════════════════════════════════════════════════════
# 9.  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    # ── Validate environment ──────────────────────────────────────────────
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("Error: OPENAI_API_KEY not set.")
        sys.exit(1)

    if not os.path.exists(PDF_PATH):
        print(f"Error: PDF not found at {PDF_PATH}")
        print("Download from: https://www.imda.gov.sg/-/media/imda/files/about/"
              "emerging-tech-and-research/artificial-intelligence/"
              "large-language-model-starter-kit.pdf")
        sys.exit(1)

    client = OpenAI(api_key=api_key)

    # ── Load Q2b baseline results ─────────────────────────────────────────
    q2b_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "q2b_results.json")
    no_rag_metrics = None
    if os.path.exists(q2b_path):
        with open(q2b_path) as f:
            q2b_data = json.load(f)
        # Compute metrics from Q2b for comparison
        valid = [r for r in q2b_data if r.get("judge_score", -1) >= 0]
        n     = len(valid)
        if n:
            binary  = sum(1 for r in valid if r["judge_score"] == 2) / n
            partial = sum(1 for r in valid if r["judge_score"] >= 1) / n
            avg     = sum(r["judge_score"] for r in valid) / n
            cat_s   = defaultdict(list)
            diff_s  = defaultdict(list)
            for r in valid:
                cat_s[r["category"]].append(r["judge_score"])
                diff_s[r["difficulty"]].append(r["judge_score"])
            no_rag_metrics = {
                "n": n, "binary": binary, "partial": partial, "avg_score": avg,
                "raw": q2b_data,
                "per_category":  {c: {"binary": sum(1 for x in s if x==2)/len(s),
                                      "avg": sum(s)/len(s)}
                                   for c, s in cat_s.items()},
                "per_difficulty": {d: {"binary": sum(1 for x in s if x==2)/len(s)}
                                   for d, s in diff_s.items()},
            }
        print(f"Loaded Q2b baseline: {n} results.")
    else:
        print("Warning: q2b_results.json not found — No-RAG column will show N/A.")

    # ── Build chunk store ─────────────────────────────────────────────────
    print("\nLoading and chunking PDF ...")
    pdf_text = load_pdf_text(PDF_PATH)
    chunks   = chunk_text(pdf_text, CHUNK_SIZE, CHUNK_OVERLAP)
    print(f"  {len(chunks)} chunks  (size={CHUNK_SIZE} words, overlap={CHUNK_OVERLAP})")

    print("\nBuilding / loading vector store ...")
    store = build_or_load_store(client, chunks)
    print(f"  Store shape: {store.shape}")

    # ── Run Method 1: Baseline RAG ────────────────────────────────────────
    print(f"\n{'='*60}")
    print("  METHOD 1 — Baseline RAG  (embed question → retrieve → answer)")
    print('='*60)
    baseline_results = []
    for qid, entry in BENCHMARK.items():
        print(f"  [{qid}] {entry['question'][:60]}...")
        answer  = baseline_rag_answer(client, entry["question"], store, chunks)
        verdict = judge_answer(client, entry["question"], entry["answer"], answer)
        baseline_results.append({
            "id":            qid,
            "category":      entry["category"],
            "difficulty":    entry["difficulty"],
            "answer":        answer,
            "score":         verdict.get("score", -1),
            "justification": verdict.get("justification", ""),
        })
        print(f"    → Score: {verdict.get('score','?')}/2  |  "
              f"{verdict.get('justification','')[:65]}")

    # ── Run Method 2: HyDE RAG ────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("  METHOD 2 — HyDE RAG  (generate hypothetical → embed → retrieve → answer)")
    print('='*60)
    hyde_results = []
    for qid, entry in BENCHMARK.items():
        print(f"  [{qid}] {entry['question'][:60]}...")
        answer  = hyde_rag_answer(client, entry["question"], store, chunks)
        verdict = judge_answer(client, entry["question"], entry["answer"], answer)
        hyde_results.append({
            "id":            qid,
            "category":      entry["category"],
            "difficulty":    entry["difficulty"],
            "answer":        answer,
            "score":         verdict.get("score", -1),
            "justification": verdict.get("justification", ""),
        })
        print(f"    → Score: {verdict.get('score','?')}/2  |  "
              f"{verdict.get('justification','')[:65]}")

    # ── Save results ──────────────────────────────────────────────────────
    out = {"baseline_rag": baseline_results, "hyde_rag": hyde_results}
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "q3a_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {out_path}")

    # ── Compute metrics and print report ─────────────────────────────────
    baseline_metrics = compute_metrics(baseline_results)
    hyde_metrics     = compute_metrics(hyde_results)
    print_report(baseline_results, baseline_metrics,
                 hyde_results,     hyde_metrics,
                 no_rag_metrics)


if __name__ == "__main__":
    main()
