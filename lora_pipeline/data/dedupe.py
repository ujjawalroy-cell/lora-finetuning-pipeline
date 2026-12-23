"""Near-duplicate detection with TF-IDF cosine similarity.

Contracts are full of boilerplate. "This Agreement may be executed in counterparts..."
appears thousands of times in LEDGAR with only the party names changed. If one copy
lands in train and a near-copy lands in test, the test set rewards memorisation and
the reported accuracy is inflated. That is *data leakage*.

LEDGAR does not tell us which filing a clause came from, so we cannot simply split by
source document. Instead we compare the clauses themselves:

1. Represent every clause as a TF-IDF vector over words and word pairs.
2. Cosine similarity between two vectors is ~1.0 for near-identical text and falls
   quickly as wording diverges.
3. Walk through the clauses in a random order and keep one only if it is less than
   `threshold` similar to everything already kept ("greedy de-duplication").

After step 3, *every* pair of kept clauses is below the threshold, so any random
train/val/test split of them is leakage-free at that threshold. `leakage_report`
verifies this after the split instead of trusting it.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer


def make_vectorizer() -> TfidfVectorizer:
    # Word unigrams + bigrams catch reordered boilerplate; sublinear tf stops one
    # repeated word ("Agreement") from dominating. Rows are L2-normalised, so a dot
    # product between two rows *is* their cosine similarity.
    return TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, lowercase=True, min_df=1)


def greedy_dedupe(matrix: sparse.csr_matrix, threshold: float) -> list[int]:
    """Indices of rows to keep so that no two kept rows have cosine >= threshold."""
    sims = (matrix @ matrix.T).toarray()
    kept: list[int] = []
    for i in range(sims.shape[0]):
        if not kept or sims[i, kept].max() < threshold:
            kept.append(i)
    return kept


def max_similarity(query: sparse.csr_matrix, reference: sparse.csr_matrix) -> np.ndarray:
    """For each query row, its highest cosine similarity to any reference row."""
    if query.shape[0] == 0 or reference.shape[0] == 0:
        return np.zeros(query.shape[0])
    return np.asarray((query @ reference.T).max(axis=1).todense()).ravel()


def leakage_report(
    vectorizer: TfidfVectorizer,
    splits: dict[str, Sequence[str]],
    threshold: float,
    reference: str = "train",
) -> dict[str, dict[str, float]]:
    """Similarity of every non-train example to its nearest neighbour in train."""
    ref = vectorizer.transform(splits[reference])
    report: dict[str, dict[str, float]] = {}
    for name, texts in splits.items():
        if name == reference:
            continue
        sims = max_similarity(vectorizer.transform(texts), ref)
        report[f"{name}_vs_{reference}"] = {
            "max": round(float(sims.max()), 4) if len(sims) else 0.0,
            "p99": round(float(np.quantile(sims, 0.99)), 4) if len(sims) else 0.0,
            "mean": round(float(sims.mean()), 4) if len(sims) else 0.0,
            "n_at_or_above_threshold": int((sims >= threshold).sum()),
            "threshold": threshold,
        }
    return report
