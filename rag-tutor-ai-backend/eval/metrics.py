"""
Retrieval metrics with binary relevance. Pure functions, no I/O.

`retrieved` is the ranked list of keys the search returned and `relevant` is
the set of keys that answer the question. Keys are chunk IDs or pages (see
eval/corpus_index.py). When several retrieved chunks share a key, as happens
when matching by page, only the first one earns credit, but every chunk still
takes up a rank because it takes up a slot in the prompt.
"""

import math
import random

METRIC_NAMES = ("hit_rate", "recall", "mrr", "ndcg")


def score_question(retrieved, relevant, k):
    """Hit rate, recall, reciprocal rank and nDCG at k for one question."""
    relevant = set(relevant)

    if not relevant:
        raise ValueError("a scored question needs at least one relevant key")

    found_ranks = []
    seen = set()

    for rank, key in enumerate(retrieved[:k], start=1):
        if key in relevant and key not in seen:
            seen.add(key)
            found_ranks.append(rank)

    dcg = sum(1 / math.log2(rank + 1) for rank in found_ranks)
    ideal_dcg = sum(
        1 / math.log2(rank + 1)
        for rank in range(1, min(len(relevant), k) + 1)
    )

    return {
        "hit_rate": 1.0 if found_ranks else 0.0,
        "recall": len(found_ranks) / len(relevant),
        "mrr": 1 / found_ranks[0] if found_ranks else 0.0,
        "ndcg": dcg / ideal_dcg,
    }


def mean(values):
    return sum(values) / len(values)


def paired_bootstrap_interval(scores, baseline, samples=2000, seed=0):
    """
    95% interval for mean(scores - baseline) over the same questions.

    An interval that includes 0 means the golden set is too small to tell the
    two settings apart.
    """
    if len(scores) != len(baseline):
        raise ValueError("paired scores must cover the same questions")

    differences = [new - old for new, old in zip(scores, baseline)]
    generator = random.Random(seed)
    means = sorted(
        mean(generator.choices(differences, k=len(differences)))
        for _ in range(samples)
    )

    return means[int(0.025 * samples)], means[int(0.975 * samples) - 1]
