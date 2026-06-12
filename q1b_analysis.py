"""
ICT302 ECA Question 1b
Performance Analysis: GloVe 50d vs FastText 300d
Evaluates both models on the analogy benchmark and reports
per-category accuracy, semantic vs syntactic breakdown, and OOV rates
to explain the observed performance differences between the two models.
"""

import os
import numpy as np

# ── Paths ──────────────────────────────────────────────────────────────────
# Kaggle input directories — ict302 holds the embedding files,
# question-data holds the 14 analogy category .txt files.
DATASETS_DIR  = "/kaggle/input/datasets/fawcetteugene/ict302"
ANALOGIES_DIR = "/kaggle/input/datasets/fawcetteugene/question-data"

glove_path    = os.path.join(DATASETS_DIR, "glove.6B.50d.txt")
fasttext_path = os.path.join(DATASETS_DIR, "wiki-news-300d-1M.vec")
analogy_dir   = ANALOGIES_DIR

# ── Loaders ────────────────────────────────────────────────────────────────

def load_vectors_full(filepath):
    """
    Load ALL word vectors from a plain-text embedding file (GloVe format).
    Each line: <word> <float1> ... <floatN>
    Returns:
      - words      : ordered list of vocabulary words
      - matrix     : (vocab_size, dim) float32 array, L2-normalised
      - word_to_idx: dict mapping word -> row index in matrix
    L2-normalising every row means dot product == cosine similarity,
    which is required by the 3CosAdd analogy evaluation method.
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
            word_to_idx[word] = idx              # record row position for fast lookup

    # Stack list of vectors into a 2-D matrix for fast batch operations
    matrix = np.stack(vectors)

    # L2-normalise each row so that dot product == cosine similarity
    norms  = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1                        # guard against zero-length vectors
    matrix = matrix / norms
    return words, matrix, word_to_idx


def load_vectors_filtered(filepath, keep_words):
    """
    Load ONLY the vectors whose words appear in the analogy test set (FastText).
    The full FastText file contains 1M words — filtering to the ~905 test words
    reduces memory usage and load time significantly.
    Returns: dict of word -> L2-normalised float32 vector.
    """
    vectors = {}
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            word = parts[0]
            if word in keep_words:               # only load words needed for evaluation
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
    Parse one analogy category file into a list of (a, b, c, [d]) tuples.
    Format per line: a b c d  — task is 'a:b :: c:?' with answer d.
    The answer is stored as a list to allow multiple valid answers if present.
    Lines with fewer than 4 tokens (e.g. comment headers) are skipped.
    """
    analogies = []
    with open(filepath, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 4:
                continue                         # skip header/blank lines
            analogies.append((parts[0], parts[1], parts[2], parts[3:]))
    return analogies


def load_all_analogies(analogy_dir):
    """
    Load all 14 analogy benchmark categories from the test directory.
    The benchmark is split into:
      - 5 semantic categories: world knowledge (capitals, currencies, family)
      - 9 syntactic categories: grammatical rules (plurals, tenses, comparatives)
    Returns: dict of category_name -> list of (a, b, c, [d]) tuples.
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
        if os.path.exists(fp):
            all_analogies[fname.replace('.txt', '')] = read_analogy_file(fp)
        else:
            print(f"  Warning: {fp} not found, skipping.")
    return all_analogies


# ── Evaluation ─────────────────────────────────────────────────────────────

def evaluate_model(embeddings, words, matrix, idx_map, analogies_dict):
    """
    Unified 3CosAdd evaluation function for both GloVe and FastText.

    3CosAdd (Mikolov et al., 2013):
      target = normalise(v_b - v_a + v_c)
      predicted = argmax cosine_similarity(all_words, target)  excluding a, b, c

    The function handles two paths via the idx_map argument:
      - GloVe path  (idx_map is NOT None): uses pre-built full matrix
      - FastText path (idx_map IS None)  : builds a small matrix from the
                                           filtered vocabulary dict

    Questions where any input word is out-of-vocabulary (OOV) are counted
    as 'skipped' — they are excluded from the accuracy denominator so
    that OOV does not artificially inflate or deflate scores.

    Returns:
      cat_results : dict of category -> {correct, total, skipped, acc}
      overall     : dict with aggregated totals and overall accuracy
    """
    cat_results = {}
    tot_correct = tot_total = tot_skipped = 0

    # FastText path: build a matrix from the filtered vocabulary for fast
    # matrix-multiply retrieval (same approach as GloVe, just smaller vocab)
    ft_words = ft_matrix = ft_idx = None
    if idx_map is None:
        ft_words  = list(embeddings.keys())
        ft_matrix = np.stack([embeddings[w] for w in ft_words])
        ft_idx    = {w: i for i, w in enumerate(ft_words)}

    for cat, analogies in analogies_dict.items():
        correct = total = skipped = 0
        for a, b, c, correct_answers in analogies:
            total += 1

            # ── GloVe path: full vocabulary matrix ──────────────────────
            if idx_map is not None:
                if not all(w in idx_map for w in (a, b, c)):
                    skipped += 1; continue       # OOV — skip this question
                ia, ib, ic = idx_map[a], idx_map[b], idx_map[c]

                # 3CosAdd target: v_b - v_a + v_c
                target = matrix[ib] - matrix[ia] + matrix[ic]
                norm   = np.linalg.norm(target)
                if norm == 0:
                    skipped += 1; continue
                target /= norm                   # normalise to unit vector

                # Score all vocab words via single matrix-vector multiply
                scores = matrix @ target
                scores[ia] = scores[ib] = scores[ic] = -np.inf  # exclude inputs
                best = words[int(np.argmax(scores))]

            # ── FastText path: filtered vocabulary matrix ────────────────
            else:
                if not all(w in embeddings for w in (a, b, c)):
                    skipped += 1; continue       # OOV — skip this question

                # 3CosAdd target: v_b - v_a + v_c
                target = embeddings[b] - embeddings[a] + embeddings[c]
                norm   = np.linalg.norm(target)
                if norm == 0:
                    skipped += 1; continue
                target /= norm

                # Score all filtered vocab words via matrix-vector multiply
                scores = ft_matrix @ target
                for w in (a, b, c):
                    if w in ft_idx:
                        scores[ft_idx[w]] = -np.inf  # exclude inputs
                best = ft_words[int(np.argmax(scores))]

            if best in correct_answers:
                correct += 1

        # Accuracy denominator is attempted (total - skipped), not total,
        # so that OOV questions do not penalise the model unfairly
        attempted = total - skipped
        acc = correct / attempted if attempted > 0 else 0.0
        cat_results[cat] = dict(correct=correct, total=total,
                                skipped=skipped, acc=acc)
        tot_correct  += correct
        tot_total    += total
        tot_skipped  += skipped

    attempted   = tot_total - tot_skipped
    overall_acc = tot_correct / attempted if attempted > 0 else 0.0
    overall     = dict(correct=tot_correct, total=tot_total,
                       skipped=tot_skipped, acc=overall_acc)
    return cat_results, overall


# ── Analysis helpers ────────────────────────────────────────────────────────

# Semantic categories test world knowledge (capitals, currencies, family relations).
# Syntactic categories test grammatical transformations (plurals, tenses, etc.).
# This split is standard in the word embedding literature for comparing models.
SEMANTIC_CATS  = {'capital-common-countries','capital-world','city-in-state','currency','family'}
SYNTACTIC_CATS = {'gram1-adjective-to-adverb','gram2-opposite','gram3-comparative',
                  'gram4-superlative','gram5-present-participle','gram6-nationality-adjective',
                  'gram7-past-tense','gram8-plural','gram9-plural-verbs'}


def group_accuracy(cat_results, group_set):
    """
    Compute weighted accuracy over a group of categories.
    Weighted by question count so larger categories contribute proportionally.
    Skipped questions are excluded from the denominator.
    """
    c = t = 0
    for cat in group_set:
        if cat in cat_results:
            r = cat_results[cat]
            c += r['correct']
            t += r['total'] - r['skipped']      # only count attempted questions
    return (c / t * 100) if t > 0 else 0.0


def oov_rate(cat_results):
    """
    Compute the percentage of questions skipped due to out-of-vocabulary words.
    A high OOV rate means the model could not attempt many questions,
    which is a coverage disadvantage independent of embedding quality.
    """
    total_q = sum(r['total']   for r in cat_results.values())
    skipped  = sum(r['skipped'] for r in cat_results.values())
    return (skipped / total_q * 100) if total_q > 0 else 0.0


def print_analysis(glove_cat, glove_overall, ft_cat, ft_overall,
                   glove_dim, ft_dim, glove_vocab, ft_vocab):
    """
    Print three analysis tables:
      1. Per-category accuracy with delta column and directional markers
      2. Semantic vs syntactic weighted accuracy breakdown
      3. OOV rate, vocabulary size, and dimensionality comparison
    """
    sep = "=" * 72

    # ── Table 1: Per-category accuracy ─────────────────────────────────────
    # Delta (FT - GloVe) shows where FastText gains or loses relative to GloVe.
    # ▲ = FastText leads by >5pp;  ▼ = GloVe leads by >5pp
    print(f"\n{sep}")
    print("  QUESTION 1b -- Performance Analysis: GloVe 50d vs FastText 300d")
    print(sep)
    print(f"\n{'Category':<34} {'GloVe 50d':>10}   {'FastText 300d':>13}   {'Delta (FT-GV)':>13}")
    print("-" * 72)
    for cat in sorted(set(glove_cat) | set(ft_cat)):
        g     = glove_cat.get(cat, {}).get('acc', 0) * 100
        f     = ft_cat.get(cat,   {}).get('acc', 0) * 100
        delta = f - g
        # Flag categories with large gaps (>5pp) for easy visual identification
        marker = " ^" if delta > 5 else (" v" if delta < -5 else "")
        print(f"  {cat:<32} {g:>9.2f}%   {f:>12.2f}%   {delta:>+12.2f}%{marker}")
    print("-" * 72)
    print(f"  {'OVERALL':<32} {glove_overall['acc']*100:>9.2f}%"
          f"   {ft_overall['acc']*100:>12.2f}%"
          f"   {(ft_overall['acc']-glove_overall['acc'])*100:>+12.2f}%")
    print(sep)

    # ── Table 2: Semantic vs syntactic breakdown ────────────────────────────
    # FastText's subword (character n-gram) encoding gives it a structural
    # advantage on syntactic tasks where morphologically related words
    # share n-gram components. Semantic tasks depend more on corpus size.
    g_sem  = group_accuracy(glove_cat, SEMANTIC_CATS)
    g_syn  = group_accuracy(glove_cat, SYNTACTIC_CATS)
    ft_sem = group_accuracy(ft_cat,    SEMANTIC_CATS)
    ft_syn = group_accuracy(ft_cat,    SYNTACTIC_CATS)
    print("\n  SEMANTIC vs SYNTACTIC BREAKDOWN")
    print(f"  {'Group':<20} {'GloVe 50d':>10}   {'FastText 300d':>13}   {'Delta':>8}")
    print("  " + "-" * 56)
    print(f"  {'Semantic':<20} {g_sem:>9.2f}%   {ft_sem:>12.2f}%   {ft_sem-g_sem:>+7.2f}%")
    print(f"  {'Syntactic':<20} {g_syn:>9.2f}%   {ft_syn:>12.2f}%   {ft_syn-g_syn:>+7.2f}%")

    # ── Table 3: OOV rates and model properties ─────────────────────────────
    # OOV rate reflects vocabulary coverage. GloVe's Wikipedia-based vocab
    # covers more proper nouns (e.g. rare capital cities) than FastText's
    # news-based vocab, which affects capital-world accuracy significantly.
    g_oov  = oov_rate(glove_cat)
    ft_oov = oov_rate(ft_cat)
    print(f"\n  OOV / SKIPPED RATE")
    print(f"  {'Model':<20} {'OOV %':>10}   {'Vocab size':>12}   {'Dimensions':>10}")
    print("  " + "-" * 56)
    print(f"  {'GloVe 50d':<20} {g_oov:>9.2f}%   {glove_vocab:>12,}   {glove_dim:>10}")
    print(f"  {'FastText 300d':<20} {ft_oov:>9.2f}%   {ft_vocab:>12,}   {ft_dim:>10}")
    print(sep)


# ── Run ────────────────────────────────────────────────────────────────────

# Verify all required files and directories are present before starting
for path in [glove_path, fasttext_path, analogy_dir]:
    assert os.path.exists(path), f"Not found: {path}"

# Load all 14 analogy category files from the benchmark directory
print("Loading analogy test set ...")
analogies = load_all_analogies(analogy_dir)
total_q   = sum(len(v) for v in analogies.values())
print(f"  {total_q:,} questions across {len(analogies)} categories.")

# Collect every unique word in the test set (used to filter FastText vocab)
all_test_words = set()
for cat_analogies in analogies.values():
    for a, b, c, correct in cat_analogies:
        all_test_words.update([a, b, c] + correct)

# Load full GloVe 50d vocabulary — 400k words is manageable in memory
print("\nLoading GloVe 50d ...")
glove_words, glove_matrix, glove_idx = load_vectors_full(glove_path)
glove_dim   = glove_matrix.shape[1]
glove_vocab = len(glove_words)
print(f"  Vocab: {glove_vocab:,}  |  Dim: {glove_dim}")

# Load FastText filtered to test-set words only — avoids loading all 1M vectors
print("Loading FastText 300d (filtered) ...")
ft_vecs  = load_vectors_filtered(fasttext_path, all_test_words)
ft_dim   = next(iter(ft_vecs.values())).shape[0] if ft_vecs else 300
ft_vocab = len(ft_vecs)
print(f"  Filtered vocab: {ft_vocab:,}  |  Dim: {ft_dim}")

# Evaluate GloVe — pass the full matrix and index map (GloVe path in evaluate_model)
print("\nEvaluating GloVe 50d ...")
glove_cat, glove_overall = evaluate_model(None, glove_words, glove_matrix, glove_idx, analogies)

# Evaluate FastText — pass the embeddings dict and None for matrix/idx_map (FastText path)
print("Evaluating FastText 300d ...")
ft_cat, ft_overall = evaluate_model(ft_vecs, None, None, None, analogies)

# Print the three analysis tables
print_analysis(glove_cat, glove_overall, ft_cat, ft_overall,
               glove_dim, ft_dim, glove_vocab, ft_vocab)
