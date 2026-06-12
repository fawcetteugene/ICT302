# ═══════════════════════════════════════════════════════════════════════════
# ICT302 ECA — Question 4b: Implementation (Kaggle Cell)
# HyDE + Cross-Encoder Re-Ranking  vs  HyDE RAG  vs  No-RAG
# Fully offline — LLaMA 3.2-3B + sentence-transformers
# ═══════════════════════════════════════════════════════════════════════════

import os
import json
import subprocess
import sys
import numpy as np
from collections import defaultdict

# ── Configuration ──────────────────────────────────────────────────────────
MODEL_REPO        = "bartowski/Llama-3.2-3B-Instruct-GGUF"
MODEL_FILE        = "Llama-3.2-3B-Instruct-Q4_K_M.gguf"
MODEL_PATH        = f"/kaggle/working/{MODEL_FILE}"
PDF_PATH          = "/kaggle/input/datasets/fawcetteugene/ict302/large-language-model-starter-kit.pdf"
CACHE_PATH        = "/kaggle/working/q3a_chunk_cache.json"   # reuse Q3a cache
Q2B_PATH          = "/kaggle/working/q2b_results.json"
Q3A_PATH          = "/kaggle/working/q3a_results.json"
SAVE_PATH         = "/kaggle/working/q4b_results.json"

CHUNK_SIZE        = 400
CHUNK_OVERLAP     = 80
RETRIEVAL_TOP_K   = 20     # bi-encoder candidate pool
RERANK_TOP_K      = 5      # kept after cross-encoder re-ranking
CROSS_ENC_MODEL   = "cross-encoder/ms-marco-MiniLM-L-6-v2"
N_CTX             = 4096
N_THREADS         = 4
TEMPERATURE       = 0.0

# ── BENCHMARK must already exist in session (run Q2a cell first) ───────────

# ══════════════════════════════════════════════════════════════════════════════
# SETUP
# ══════════════════════════════════════════════════════════════════════════════

def setup():
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q",
         "llama-cpp-python", "huggingface_hub",
         "sentence-transformers", "PyPDF2"],
        check=True
    )
    if not os.path.exists(MODEL_PATH):
        print(f"Downloading {MODEL_FILE} (~1.7 GB) ...")
        from huggingface_hub import hf_hub_download
        hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE,
                        local_dir="/kaggle/working")
        print("  Done.")
    else:
        print(f"  Model cached: {MODEL_PATH}")

setup()

from llama_cpp import Llama
from sentence_transformers import SentenceTransformer, CrossEncoder
import PyPDF2

print("\nLoading LLaMA model ...")
llm = Llama(model_path=MODEL_PATH, n_ctx=N_CTX, n_threads=N_THREADS, verbose=False)
print("  LLaMA ready.")

print("Loading bi-encoder (all-MiniLM-L6-v2) ...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")
print("  Bi-encoder ready.")

print(f"Loading cross-encoder ({CROSS_ENC_MODEL}) ...")
cross_encoder = CrossEncoder(CROSS_ENC_MODEL)
print("  Cross-encoder ready.\n")

# ══════════════════════════════════════════════════════════════════════════════
# PDF LOADING & CHUNKING
# ══════════════════════════════════════════════════════════════════════════════

def load_pdf_text(path):
    parts = []
    with open(path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            t = page.extract_text()
            if t:
                parts.append(t)
    return "\n".join(parts)

def chunk_text(text, chunk_size, overlap):
    words, chunks, start = text.split(), [], 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start += chunk_size - overlap
    return chunks

# ══════════════════════════════════════════════════════════════════════════════
# VECTOR STORE  (reuse Q3a cache if available)
# ══════════════════════════════════════════════════════════════════════════════

def build_or_load_store(chunks):
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH) as f:
            cached = json.load(f)
        if cached.get("n_chunks") == len(chunks):
            print("  Loaded chunk embeddings from Q3a cache.")
            return np.array(cached["embeddings"], dtype=np.float32)
        print("  Cache mismatch — rebuilding ...")
    print(f"  Embedding {len(chunks)} chunks ...")
    matrix = embedder.encode(chunks, batch_size=64,
                             show_progress_bar=True,
                             normalize_embeddings=True).astype(np.float32)
    with open(CACHE_PATH, "w") as f:
        json.dump({"n_chunks": len(chunks), "embeddings": matrix.tolist()}, f)
    print(f"  Saved to {CACHE_PATH}")
    return matrix

def embed_query(text):
    return embedder.encode([text], normalize_embeddings=True)[0].astype(np.float32)

def retrieve_candidates(query_vec, store, chunks, top_k):
    scores  = store @ query_vec
    indices = np.argsort(scores)[::-1][:top_k]
    return [(int(i), chunks[i]) for i in indices]

def rerank_chunks(question, candidates, top_k):
    """Cross-encoder: jointly score (question, chunk) pairs."""
    pairs  = [(question, chunk) for _, chunk in candidates]
    scores = cross_encoder.predict(pairs)
    ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
    return [chunk for _, (_, chunk) in ranked[:top_k]]

# ══════════════════════════════════════════════════════════════════════════════
# LLM HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def chat(system, user, max_tokens=512, temperature=TEMPERATURE):
    response = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return response["choices"][0]["message"]["content"].strip()

RAG_SYSTEM = (
    "You are an expert assistant on AI ethics and LLM safety testing, "
    "specifically the IMDA LLM Starter Kit. "
    "Answer the question using ONLY the provided context. "
    "If the context does not contain the answer, say 'I don't know'."
)

HYDE_GEN_SYSTEM = (
    "You are an AI safety expert. Given a question about the IMDA LLM Starter Kit, "
    "write a concise 2-3 sentence hypothetical answer as if extracted from the handbook. "
    "Do NOT say you are guessing — just write the hypothetical passage."
)

JUDGE_SYSTEM = (
    "You are a strict but fair examiner evaluating answers about AI ethics "
    "and LLM safety testing guidelines, specifically the IMDA LLM Starter Kit.\n"
    "Score the candidate answer on a scale of 0 to 2:\n"
    "  2 = Correct: captures all key points.\n"
    "  1 = Partial: right direction but missing key points or minor inaccuracy.\n"
    "  0 = Incorrect: wrong, irrelevant, or most key points missing.\n"
    "Respond ONLY with valid JSON, no extra text:\n"
    '{"score": <0|1|2>, "justification": "<one sentence>"}'
)

JUDGE_TEMPLATE = (
    "Question: {question}\n\nReference Answer: {reference}\n\n"
    "Candidate Answer: {candidate}\n\nScore the candidate answer. Respond only with JSON."
)

def judge_answer(question, reference, candidate):
    prompt = JUDGE_TEMPLATE.format(
        question=question, reference=reference, candidate=candidate)
    raw   = chat(JUDGE_SYSTEM, prompt, max_tokens=128, temperature=0.0)
    raw   = raw.replace("```json","").replace("```","").strip()
    start = raw.find("{"); end = raw.rfind("}") + 1
    if start != -1 and end > start:
        raw = raw[start:end]
    try:
        return json.loads(raw)
    except Exception as e:
        return {"score": -1, "justification": f"Parse error: {e} | {raw[:60]}"}

# ══════════════════════════════════════════════════════════════════════════════
# HyDE + CROSS-ENCODER RE-RANK PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def hyde_rerank_answer(question, store, chunks):
    """
    Step 1: HyDE — generate hypothetical answer, embed it
    Step 2: Bi-encoder retrieval — fetch RETRIEVAL_TOP_K candidates
    Step 3: Cross-encoder re-rank — jointly score (question, chunk) pairs
    Step 4: Keep RERANK_TOP_K best chunks
    Step 5: LLaMA generates final answer
    """
    # Step 1
    hypothetical = chat(HYDE_GEN_SYSTEM, question, max_tokens=150, temperature=0.3)
    # Step 2
    hyp_vec    = embed_query(hypothetical)
    candidates = retrieve_candidates(hyp_vec, store, chunks, RETRIEVAL_TOP_K)
    # Step 3 & 4
    top_chunks = rerank_chunks(question, candidates, RERANK_TOP_K)
    ctx_str    = "\n\n---\n\n".join(top_chunks)
    # Step 5
    prompt = f"Context:\n{ctx_str}\n\nQuestion: {question}"
    return chat(RAG_SYSTEM, prompt)

# ══════════════════════════════════════════════════════════════════════════════
# METRICS
# ══════════════════════════════════════════════════════════════════════════════

def compute_metrics(results):
    valid     = [r for r in results if r["score"] >= 0]
    n         = len(valid)
    if n == 0:
        return {}
    binary    = sum(1 for r in valid if r["score"] == 2) / n
    partial   = sum(1 for r in valid if r["score"] >= 1) / n
    avg_score = sum(r["score"] for r in valid) / n
    cat_s     = defaultdict(list)
    diff_s    = defaultdict(list)
    for r in valid:
        cat_s[r["category"]].append(r["score"])
        diff_s[r["difficulty"]].append(r["score"])
    per_cat  = {c: {"n": len(s), "binary": sum(1 for x in s if x==2)/len(s),
                    "partial": sum(1 for x in s if x>=1)/len(s),
                    "avg": sum(s)/len(s)} for c, s in cat_s.items()}
    per_diff = {d: {"n": len(s), "binary": sum(1 for x in s if x==2)/len(s)}
                for d, s in diff_s.items()}
    return {"n": n, "binary": binary, "partial": partial,
            "avg_score": avg_score,
            "per_category": per_cat, "per_difficulty": per_diff}

def load_metrics_from_json(path, key=None):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        data = json.load(f)
    rows = data.get(key, data) if key else data
    if isinstance(rows, list):
        score_key = "judge_score" if "judge_score" in (rows[0] if rows else {}) else "score"
        valid = [r for r in rows if r.get(score_key, -1) >= 0]
        n = len(valid)
        if n == 0:
            return None
        cat_s  = defaultdict(list)
        diff_s = defaultdict(list)
        for r in valid:
            cat_s[r["category"]].append(r[score_key])
            diff_s[r["difficulty"]].append(r[score_key])
        return {
            "n": n,
            "binary":  sum(1 for r in valid if r[score_key]==2)/n,
            "partial": sum(1 for r in valid if r[score_key]>=1)/n,
            "avg_score": sum(r[score_key] for r in valid)/n,
            "raw": rows,
            "per_category":  {c: {"binary": sum(1 for x in s if x==2)/len(s)}
                              for c, s in cat_s.items()},
            "per_difficulty": {d: {"binary": sum(1 for x in s if x==2)/len(s)}
                               for d, s in diff_s.items()},
        }
    return None

# ══════════════════════════════════════════════════════════════════════════════
# REPORTING
# ══════════════════════════════════════════════════════════════════════════════

def print_report(rr_results, rr_m, hyde_m, norag_m):
    SEP = "=" * 80

    norag_lk = {r["id"]: r.get("judge_score","?")
                for r in (norag_m.get("raw",[]) if norag_m else [])}
    hyde_lk  = {}
    if os.path.exists(Q3A_PATH):
        with open(Q3A_PATH) as f:
            q3a = json.load(f)
        hyde_lk = {r["id"]: r["score"] for r in q3a.get("hyde_rag",[])}
    rr_lk = {r["id"]: r["score"] for r in rr_results}

    print(f"\n{SEP}")
    print("  QUESTION 4b — HyDE + Cross-Encoder Re-Ranking  (offline LLaMA)")
    print(f"  Bi-encoder pool : {RETRIEVAL_TOP_K} candidates")
    print(f"  Re-ranker       : {CROSS_ENC_MODEL}")
    print(f"  Final top-k     : {RERANK_TOP_K} chunks passed to LLaMA")
    print(SEP)
    print(f"  {'ID':<5} {'Category':<30} {'Diff':<7}  "
          f"{'No-RAG':>7}  {'HyDE RAG':>9}  {'HyDE+Rerank':>12}")
    print("  " + "-" * 76)
    for qid, entry in BENCHMARK.items():
        print(f"  {qid:<5} {entry['category']:<30} {entry['difficulty']:<7}  "
              f"{str(norag_lk.get(qid,'?')):>7}  "
              f"{str(hyde_lk.get(qid,'?')):>9}  "
              f"{str(rr_lk.get(qid,'?')):>12}")

    def pct(m, k): return f"{m.get(k,0)*100:.2f}%" if m else "N/A"
    def sc(m):     return f"{m['avg_score']:.3f}" if m and "avg_score" in m else "N/A"
    nm = norag_m or {}
    hm = hyde_m  or {}

    print(f"\n{SEP}")
    print("  SUMMARY METRICS")
    print(SEP)
    print(f"  {'Metric':<28} {'No-RAG':>10}  {'HyDE RAG':>10}  {'HyDE+Rerank':>12}")
    print("  " + "-" * 64)
    print(f"  {'Binary accuracy (score=2)':<28} {pct(nm,'binary'):>10}  "
          f"{pct(hm,'binary'):>10}  {pct(rr_m,'binary'):>12}")
    print(f"  {'Partial accuracy (score>=1)':<28} {pct(nm,'partial'):>10}  "
          f"{pct(hm,'partial'):>10}  {pct(rr_m,'partial'):>12}")
    print(f"  {'Average score (/2)':<28} {sc(nm):>10}  {sc(hm):>10}  {sc(rr_m):>12}")

    print(f"\n  PER-CATEGORY BINARY ACCURACY")
    print(f"  {'Category':<35} {'No-RAG':>8}  {'HyDE RAG':>9}  {'HyDE+Rerank':>12}")
    print("  " + "-" * 68)
    for cat in sorted(rr_m.get("per_category",{}).keys()):
        nra = nm.get("per_category",{}).get(cat,{}).get("binary",0)
        ha  = hm.get("per_category",{}).get(cat,{}).get("binary",0)
        rra = rr_m["per_category"].get(cat,{}).get("binary",0)
        print(f"  {cat:<35} {nra*100:>7.1f}%  {ha*100:>8.1f}%  {rra*100:>11.1f}%")

    print(f"\n  PER-DIFFICULTY BINARY ACCURACY")
    print(f"  {'Difficulty':<14} {'No-RAG':>8}  {'HyDE RAG':>9}  {'HyDE+Rerank':>12}")
    print("  " + "-" * 46)
    for diff in ["easy", "medium", "hard"]:
        nra = nm.get("per_difficulty",{}).get(diff,{}).get("binary",0)
        ha  = hm.get("per_difficulty",{}).get(diff,{}).get("binary",0)
        rra = rr_m.get("per_difficulty",{}).get(diff,{}).get("binary",0)
        print(f"  {diff:<14} {nra*100:>7.1f}%  {ha*100:>8.1f}%  {rra*100:>11.1f}%")

    # Effectiveness summary
    print(f"\n{SEP}")
    print("  EFFECTIVENESS EVALUATION")
    print(SEP)
    nr_bin = nm.get("binary",0)*100 if nm else 0
    hd_bin = hm.get("binary",0)*100 if hm else 0
    rr_bin = rr_m.get("binary",0)*100
    print(f"  No-RAG binary accuracy   : {nr_bin:.2f}%")
    print(f"  HyDE RAG binary accuracy : {hd_bin:.2f}%  (delta vs No-RAG: {hd_bin-nr_bin:+.2f}%)")
    print(f"  HyDE+Rerank accuracy     : {rr_bin:.2f}%  (delta vs No-RAG: {rr_bin-nr_bin:+.2f}%)")
    print(f"  Re-ranking gain over HyDE: {rr_bin-hd_bin:+.2f}%")
    print(SEP)

# ══════════════════════════════════════════════════════════════════════════════
# RUN
# ══════════════════════════════════════════════════════════════════════════════

# Load PDF and chunk store
print("Loading and chunking PDF ...")
pdf_text = load_pdf_text(PDF_PATH)
chunks   = chunk_text(pdf_text, CHUNK_SIZE, CHUNK_OVERLAP)
print(f"  {len(chunks)} chunks  (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")

print("\nBuilding / loading vector store ...")
store = build_or_load_store(chunks)
print(f"  Store shape: {store.shape}")

# Load prior metrics
norag_metrics = load_metrics_from_json(Q2B_PATH)
hyde_metrics  = load_metrics_from_json(Q3A_PATH, key="hyde_rag")
if norag_metrics:
    print(f"Loaded No-RAG baseline   : {norag_metrics['n']} results")
if hyde_metrics:
    print(f"Loaded HyDE RAG results  : {hyde_metrics['n']} results")

# Run HyDE + Re-rank
print(f"\n{'='*60}")
print("  HyDE + Cross-Encoder Re-Ranking")
print(f"  Pool={RETRIEVAL_TOP_K} → Re-rank → Top-{RERANK_TOP_K} → LLaMA")
print('='*60)

rerank_results = []
for qid, entry in BENCHMARK.items():
    print(f"  [{qid}] {entry['question'][:60]}...")
    answer  = hyde_rerank_answer(entry["question"], store, chunks)
    verdict = judge_answer(entry["question"], entry["answer"], answer)
    rerank_results.append({
        "id":            qid,
        "category":      entry["category"],
        "difficulty":    entry["difficulty"],
        "answer":        answer,
        "score":         verdict.get("score", -1),
        "justification": verdict.get("justification", ""),
    })
    print(f"    -> Score: {verdict.get('score','?')}/2  |  "
          f"{verdict.get('justification','')[:65]}")

with open(SAVE_PATH, "w", encoding="utf-8") as f:
    json.dump(rerank_results, f, indent=2, ensure_ascii=False)
print(f"\nResults saved to: {SAVE_PATH}")

rr_metrics = compute_metrics(rerank_results)
print_report(rerank_results, rr_metrics, hyde_metrics, norag_metrics)
