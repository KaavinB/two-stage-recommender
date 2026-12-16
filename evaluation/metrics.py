"""Recall@k and binary-relevance NDCG@k, averaged over every customer with ground truth."""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Mapping, Sequence


def _check_inputs(relevant: Collection[int], k: int) -> None:
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if len(relevant) == 0:
        raise ValueError("relevant items must not be empty")


def recall_at_k(recommended: Sequence[int], relevant: Collection[int], k: int) -> float:
    """Fraction of the distinct relevant items found in the top ``k`` recommendations."""
    _check_inputs(relevant, k)
    relevant_set = set(relevant)
    return len(set(recommended[:k]) & relevant_set) / len(relevant_set)


def ndcg_at_k(recommended: Sequence[int], relevant: Collection[int], k: int) -> float:
    """NDCG@k with binary gains; a repeated recommendation earns nothing after its first rank."""
    _check_inputs(relevant, k)
    relevant_set = set(relevant)
    seen: set[int] = set()
    dcg = 0.0
    for position, item in enumerate(recommended[:k]):
        if item in relevant_set and item not in seen:
            dcg += 1.0 / math.log2(position + 2)
        seen.add(item)
    ideal_hits = min(k, len(relevant_set))
    idcg = sum(1.0 / math.log2(position + 2) for position in range(ideal_hits))
    return dcg / idcg


def evaluate_recommendations(
    ground_truth: Mapping[int, Collection[int]],
    recommend_fn: Callable[[int], Sequence[int]],
    recall_ks: Sequence[int] = (100,),
    ndcg_ks: Sequence[int] = (10,),
) -> dict[str, float]:
    """Average metrics over every customer in ``ground_truth``, cold-start customers included.

    ``recommend_fn(customer_idx)`` must return a ranked list at least ``max(k)`` long to be
    scored fairly; shorter lists simply score lower.
    """
    if not ground_truth:
        raise ValueError("ground_truth must contain at least one customer")
    totals = {f"recall@{k}": 0.0 for k in recall_ks} | {f"ndcg@{k}": 0.0 for k in ndcg_ks}
    for customer_idx, relevant in ground_truth.items():
        recommended = list(recommend_fn(customer_idx))
        for k in recall_ks:
            totals[f"recall@{k}"] += recall_at_k(recommended, relevant, k)
        for k in ndcg_ks:
            totals[f"ndcg@{k}"] += ndcg_at_k(recommended, relevant, k)
    n_customers = len(ground_truth)
    return {"n_customers": n_customers} | {
        name: total / n_customers for name, total in totals.items()
    }
