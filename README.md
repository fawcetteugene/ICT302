# ICT302 — NLP & LLM Evaluation Coursework

Python coursework for **ICT302** covering word embedding evaluation, AI ethics benchmarking, retrieval-augmented generation (RAG), and cross-encoder re-ranking. Scripts are designed to run on **Kaggle** or locally with the required datasets and API keys.

## Overview

This repository contains the End-of-Course Assessment (ECA) deliverables for ICT302. The work progresses through four main areas:

1. **Word embedding evaluation** — Compare GloVe 50d and FastText 300d on analogy tasks using 3CosAdd retrieval.
2. **AI ethics benchmarking** — A 25-question gold-standard benchmark grounded in the IMDA LLM Starter Kit, with local LLaMA 3.2-3B evaluation and error analysis.
3. **RAG comparison** — Baseline naive RAG vs. HyDE (Hypothetical Document Embeddings) over the IMDA handbook.
4. **Re-ranking** — HyDE + cross-encoder re-ranking vs. HyDE-only and no-RAG baselines (fully offline with LLaMA 3.2-3B).

## 💰 Support the Project

If you find this project valuable, please consider supporting its continued development.

[![Donate-Paystack](https://img.shields.io/badge/Donate-Paystack-00BFFF?style=for-the-badge&logo=paystack&logoColor=white)](https://paystack.shop/pay/fawcettdonations)

**Contact:**

- WhatsApp: +254794689731
- LinkedIn: https://www.linkedin.com/in/fawcetteugene/

## Features

| Script | Description |
|--------|-------------|
| `q1a_embedding_eval.py` | Word analogy evaluation: GloVe 50d vs FastText 300d (3CosAdd) |
| `q1b_analysis.py` | Per-category accuracy, semantic/syntactic breakdown, OOV analysis |
| `q2a_benchmark.py` | 25 QA pairs covering IMDA LLM Starter Kit risk areas |
| `q2b_evaluate.py` | Local LLaMA 3.2-3B evaluation with LLM-as-a-Judge scoring |
| `q2c_error_analysis.py` | Error type classification from Q2b results |
| `q3a_rag_comparison.py` | Baseline RAG vs HyDE RAG (OpenAI embeddings + GPT) |
| `q4a_reranking.py` | HyDE + cross-encoder re-ranking (offline LLaMA + sentence-transformers) |

Also included:

- `evaluation_results.json` / `evaluation_results_advanced.json` — Embedding evaluation outputs
- `large-language-model-starter-kit.pdf` — IMDA LLM Starter Kit (source document for RAG)
- `GloVe-master/` — Stanford GloVe tooling and analogy question datasets

## Tech Stack

- **Language:** Python 3
- **Numerics:** NumPy
- **Embeddings:** GloVe, FastText, OpenAI `text-embedding-3-small`, sentence-transformers
- **LLMs:** OpenAI GPT-4.1 (Q3a), LLaMA 3.2-3B-Instruct GGUF via `llama-cpp-python` (Q2b, Q4a)
- **RAG:** PyPDF2 chunking, cosine retrieval, HyDE, cross-encoder re-ranking (`ms-marco-MiniLM-L-6-v2`)
- **Platform:** Kaggle notebooks (primary), local execution supported

## Prerequisites

### Python packages

```bash
pip install numpy openai PyPDF2 sentence-transformers llama-cpp-python huggingface_hub
```

### Environment variables

```bash
# Required for Q3a (OpenAI-based RAG)
export OPENAI_API_KEY="sk-..."
```

### Large datasets (not in repo)

Embedding files exceed GitHub's file size limit and are listed in `.gitignore`. Download and place them in the project root (or update paths in the scripts):

| File | Source |
|------|--------|
| `glove.6B.50d.txt` | [Stanford GloVe](https://nlp.stanford.edu/projects/glove/) |
| `glove.6B.100d.txt` | Stanford GloVe |
| `glove.6B.200d.txt` | Stanford GloVe |
| `glove.6B.300d.txt` | Stanford GloVe |
| `wiki-news-300d-1M.vec` | [FastText English vectors](https://fasttext.cc/docs/en/english-vectors.html) |

For Kaggle, upload these as a dataset and point `DATASETS_DIR` in the scripts to your Kaggle input path.

## Installation & Usage

### Clone the repository

```bash
git clone https://github.com/fawcetteugene/ICT302.git
cd ICT302
```

### Question 1 — Word embeddings

```bash
# After placing glove.6B.50d.txt and wiki-news-300d-1M.vec in the project root
python q1a_embedding_eval.py
python q1b_analysis.py
```

### Question 2 — Ethics benchmark

```bash
python q2a_benchmark.py    # Defines the benchmark (imported by other scripts)
python q2b_evaluate.py   # Runs LLaMA 3.2-3B evaluation (downloads ~1.7 GB model)
python q2c_error_analysis.py  # Requires q2b_results.json
```

### Question 3 — RAG comparison

```bash
# Requires OPENAI_API_KEY and large-language-model-starter-kit.pdf
python q3a_rag_comparison.py
```

### Question 4 — Re-ranking

```bash
# Fully offline; requires q2b_results.json and q3a chunk cache
python q4a_reranking.py
```

## Project Structure

```
ICT302/
├── q1a_embedding_eval.py      # Embedding analogy evaluation
├── q1b_analysis.py            # Performance analysis
├── q2a_benchmark.py             # 25-question ethics benchmark
├── q2b_evaluate.py            # LLaMA evaluation
├── q2c_error_analysis.py        # Error classification
├── q3a_rag_comparison.py        # Baseline vs HyDE RAG
├── q4a_reranking.py             # Cross-encoder re-ranking
├── evaluation_results*.json     # Q1 outputs
├── large-language-model-starter-kit.pdf
├── GloVe-master/              # GloVe source & analogy data
└── .gitignore                 # Excludes large embedding files
```

## Acknowledgments

- [Stanford GloVe](https://nlp.stanford.edu/projects/glove/) — Global Vectors for Word Representation
- [FastText](https://fasttext.cc/) — Pre-trained word vectors
- [IMDA LLM Starter Kit](https://www.imda.gov.sg/) — AI ethics evaluation framework
- [Meta LLaMA 3.2](https://ai.meta.com/) — Local inference via GGUF quantisation (bartowski)

## License

The `GloVe-master/` subdirectory is licensed under the [Apache License 2.0](GloVe-master/LICENSE) (Stanford NLP Group).
