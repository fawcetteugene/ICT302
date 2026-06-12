#!/usr/bin/env python3
"""
ICT302 ECA Question 1a
Word Embedding Analogy Evaluation: GloVe 50d vs FastText 300d
Uses matrix operations for fast evaluation.
"""

import os
import numpy as np

# ── Paths ──────────────────────────────────────────────────────────────────
# Define the Kaggle input directories where the datasets are stored.
# DATASETS_DIR contains the embedding files (GloVe and FastText).
# ANALOGIES_DIR contains the 14 analogy category .txt files from the GloVe repo.
DATASETS_DIR  = "/kaggle/input/datasets/fawcetteugene/ict302"
ANALOGIES_DIR = "/kaggle/input/datasets/fawcetteugene/question-data"

# Full paths to each model file and the analogy test directory
glove_path    = os.path.join(DATASETS_DIR, "glove.6B.50d.txt")
fasttext_path = os.path.join(DATASETS_DIR, "wiki-news-300d-1M.vec")
analogy_dir   = ANALOGIES_DIR

# ── Loaders ────────────────────────────────────────────────────────────────

def load_vectors_full(filepath):
    """
    Load ALL word vectors from a plain-text embedding file (GloVe format).
    Each line has the format: <word> <float1> <float2> ... <floatN>
    Returns:
      - words      : list of all words in vocabulary order
      - matrix     : (vocab_size, dim) float32 array, L2-normalised
      - word_to_idx: dict mapping word -> row index in matrix
    L2-normalisation converts all vectors to unit length so that
    dot product == cosine similarity during retrieval.
    """
    words, vectors, word_to_idx = [], [], {}
    with open(filepath, 'r', encoding='utf-8') as f:
        for idx, line in enumerate(f):
            parts = line.strip().split()
            if len(parts) < 2:
                continue                          # skip blank or malformed lines
            word = parts[0]
            try:
                vec = np.array([float(x) for x in parts[1:]], dtype=np.float32)
            except ValueError:
                continue                          # skip lines with non-numeric values
            words.append(word)
            vectors.append(vec)
            word_to_idx[word] = idx              # record position for fast lookup

    # Stack list of vectors into a single 2-D NumPy matrix
    matrix = np.stack(vectors)

    # L2-normalise each row: divide by its Euclidean norm
    # After this, cosine similarity = dot product (used in 3CosAdd evaluation)
    norms  = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1                        # avoid division by zero
    matrix = matrix / norms
    return words, matrix, word_to_idx


def load_vectors_filtered(filepath, keep_words):
    """
    Load ONLY the vectors for words that appear in the analogy test set (FastText).
    Loading the full 1M-word FastText file is unnecessary — filtering to the ~905
    test words drastically reduces memory usage and loading time.
    Returns a dict: word -> L2-normalised float32 vector.
    """
    vectors = {}
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            word = parts[0]
            if word in keep_words:               # only load words we actually need
                try:
                    vec = np.array([float(x) for x in parts[1:]], dtype=np.float32)
                except ValueError:
                    continue
                norm = np.linalg.norm(vec)
                if norm != 0:
                    vec = vec / norm             # L2-normalise on load
                vectors[word] = vec
    return vectors


def read_analogy_file(filepath):
    """
    Parse one analogy category file.
    Each line contains four whitespace-separated words: a b c d
    where the task is: a is to b as c is to d  (predict d given a, b, c).
    Returns a list of tuples: (a, b, c, [d, ...])
    The answer field is a list to allow multiple correct answers.
    """
    analogies = []
    with open(filepath, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 4:
                continue                         # skip header lines or blank lines
            analogies.append((parts[0], parts[1], parts[2], parts[3:]))
    return analogies


def load_all_analogies(analogy_dir):
    """
    Load all 14 analogy category files from the analogy benchmark.
    Categories are split into:
      - Semantic (5): capitals, currencies, cities, family relations
      - Syntactic (9): grammatical transformations (plurals, tenses, etc.)
    Returns a dict: category_name -> list of (a, b, c, [d]) tuples.
    """
    category_files = [
        'capital-common-countries.txt', 'capital-world.txt',
        'city-in-state.txt',            'currency.txt',
        'family.txt',
        'gram1-adjective-to-adverb.txt','gram2-opposite.txt',
        'gram3-comparative.txt',        'gram4-superlative.txt',
        'gram5-present-participle.txt', 'gram6-nationality-adjective.txt',
        'gram7-past-tense.txt',         'gram8-plural.txt',
        'gram9-plural-verbs.txt',
    ]
    all_analogies = {}
    for fname in category_files:
        fp = os.path.join(analogy_dir, fname)
        if not os.path.exists(fp):
            print(f"Warning: {fp} not found, skipping.")
            continue
        all_analogies[fname.replace('.txt', '')] = read_analogy_file(fp)
    return all_analogies


# ── Evaluation ─────────────────────────────────────────────────────────────

def evaluate_glove(glove_words, glove_matrix, word_to_idx, analogies_dict):
    """
    Evaluate GloVe embeddings on all analogy categories using 3CosAdd.

    3CosAdd method (Mikolov et al., 2013):
      target = normalise(v_b - v_a + v_c)
      predicted word = argmax cosine_similarity(all_words, target)
      excluding a, b, c from candidates to prevent trivial answers.

    Uses fast matrix multiplication: score for all vocab words at once
    via a single dot product  (glove_matrix @ target),  which is
    equivalent to computing cosine similarity for every word simultaneously.
    """
    category_results = {}
    total_correct = total_questions = 0

    for category, analogies in analogies_dict.items():
        correct = total = 0
        for a, b, c, correct_answers in analogies:

            # Skip questions where any of the three input words is OOV
            if a not in word_to_idx or b not in word_to_idx or c not in word_to_idx:
                total += 1
                continue

            ia, ib, ic = word_to_idx[a], word_to_idx[b], word_to_idx[c]

            # Compute the 3CosAdd target vector: b - a + c
            target = glove_matrix[ib] - glove_matrix[ia] + glove_matrix[ic]
            norm   = np.linalg.norm(target)
            if norm == 0:
                total += 1
                continue
            target /= norm                       # normalise to unit vector

            # Score every word in the vocabulary via matrix-vector dot product
            scores = glove_matrix @ target

            # Exclude the three input words from being the predicted answer
            scores[ia] = scores[ib] = scores[ic] = -np.inf

            # Predicted word is the one with the highest cosine similarity
            if glove_words[int(np.argmax(scores))] in correct_answers:
                correct += 1
            total += 1

        # Store per-category accuracy
        category_results[category] = correct / total if total > 0 else 0.0
        total_correct   += correct
        total_questions += total

    overall = total_correct / total_questions if total_questions > 0 else 0.0
    return category_results, overall


def evaluate_fasttext(vectors_dict, analogies_dict):
    """
    Evaluate FastText embeddings on all analogy categories using 3CosAdd.

    FastText uses a filtered vocabulary dict rather than a full matrix,
    so we first build a matrix from the filtered words, then apply the
    same 3CosAdd matrix multiplication approach as GloVe.
    Questions where any input word is missing from the filtered vocab
    are counted as total but not correct (effectively incorrect).
    """
    category_results = {}
    total_correct = total_questions = 0

    # Build a small matrix from the filtered FastText vocabulary
    # This allows the same fast matrix-multiply retrieval as GloVe
    ft_words  = list(vectors_dict.keys())
    ft_matrix = np.stack([vectors_dict[w] for w in ft_words])
    ft_idx    = {w: i for i, w in enumerate(ft_words)}  # word -> row index

    for category, analogies in analogies_dict.items():
        correct = total = 0
        for a, b, c, correct_answers in analogies:

            # Skip if any input word is missing from the filtered FastText vocab
            if a not in vectors_dict or b not in vectors_dict or c not in vectors_dict:
                total += 1
                continue

            # 3CosAdd: compute target vector b - a + c
            target = vectors_dict[b] - vectors_dict[a] + vectors_dict[c]
            norm   = np.linalg.norm(target)
            if norm == 0:
                total += 1
                continue
            target /= norm

            # Score all filtered vocabulary words via matrix-vector dot product
            scores = ft_matrix @ target

            # Mask out the three input words
            for w in (a, b, c):
                if w in ft_idx:
                    scores[ft_idx[w]] = -np.inf

            if ft_words[int(np.argmax(scores))] in correct_answers:
                correct += 1
            total += 1

        category_results[category] = correct / total if total > 0 else 0.0
        total_correct   += correct
        total_questions += total

    overall = total_correct / total_questions if total_questions > 0 else 0.0
    return category_results, overall


# ── Run ────────────────────────────────────────────────────────────────────

# Verify that all required files and directories exist before proceeding
for path in [glove_path, fasttext_path, analogy_dir]:
    assert os.path.exists(path), f"Not found: {path}"

# Load all 14 analogy category files from the test set directory
print("Loading analogy test set...")
analogies    = load_all_analogies(analogy_dir)
total_q      = sum(len(v) for v in analogies.values())
print(f"Loaded {total_q:,} questions across {len(analogies)} categories.")

# Collect every unique word that appears in the test set (as a, b, c, or d).
# This set is used to filter the FastText vocabulary to only load what we need.
all_test_words = set()
for cat_analogies in analogies.values():
    for a, b, c, correct in cat_analogies:
        all_test_words.update([a, b, c] + correct)
print(f"Unique words in test set: {len(all_test_words)}")

# Load the full GloVe 50d vocabulary into a normalised matrix.
# GloVe has a manageable 400k vocabulary so we load it entirely.
print("\nLoading GloVe 50d ...")
glove_words, glove_matrix, glove_word_to_idx = load_vectors_full(glove_path)
print(f"  Vocabulary: {len(glove_words):,}  |  Dim: {glove_matrix.shape[1]}")

# Load only the FastText vectors we need (filtered to test-set words).
# The full FastText file has 1M words; loading all would waste memory and time.
print("Loading FastText 300d (filtered) ...")
fasttext_vecs = load_vectors_filtered(fasttext_path, all_test_words)
print(f"  Filtered vocabulary: {len(fasttext_vecs):,}")

# Run 3CosAdd evaluation on GloVe using the full vocabulary matrix
print("\nEvaluating GloVe 50d ...")
glove_cat, glove_overall = evaluate_glove(glove_words, glove_matrix, glove_word_to_idx, analogies)

# Run 3CosAdd evaluation on FastText using the filtered vocabulary matrix
print("Evaluating FastText 300d ...")
ft_cat, ft_overall = evaluate_fasttext(fasttext_vecs, analogies)

# Print per-category and overall accuracy results for both models
print("\n" + "=" * 70)
print(f"{'Category':<32} {'GloVe 50d':>10}   {'FastText 300d':>13}")
print("=" * 70)
for cat in sorted(analogies.keys()):
    g = glove_cat.get(cat, 0.0) * 100
    f = ft_cat.get(cat, 0.0) * 100
    print(f"{cat:<32} {g:>9.2f}%   {f:>12.2f}%")
print("-" * 70)
print(f"{'OVERALL':<32} {glove_overall*100:>9.2f}%   {ft_overall*100:>12.2f}%")
print("=" * 70)
