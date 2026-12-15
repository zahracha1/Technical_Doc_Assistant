
import math

RELEVANCE_THRESHOLD = 2


def precision_at_k(ranked_relevances, k=3, threshold=2):
    """Proportion de résultats pertinents dans le top-k."""

    if k <= 0:
        raise ValueError("k doit être positif")

    relevant = sum(
        score >= threshold
        for score in ranked_relevances[:k]
    )

    return relevant / k


def recall_at_k(
    ranked_relevances,
    all_relevances,
    k=3,
    threshold=2
):
    """Proportion des chunks pertinents retrouvés dans le top-k."""

    if k <= 0:
        raise ValueError("k doit être positif")

    total_relevant = sum(
        score >= threshold
        for score in all_relevances
    )

    if total_relevant == 0:
        return None

    retrieved_relevant = sum(
        score >= threshold
        for score in ranked_relevances[:k]
    )

    return retrieved_relevant / total_relevant


def reciprocal_rank(ranked_relevances, threshold=2):
    """Inverse du rang du premier résultat pertinent."""

    for rank, score in enumerate(ranked_relevances, start=1):

        if score >= threshold:
            return 1.0 / rank

    return 0.0


def dcg_at_k(relevances, k=3):
    """Discounted Cumulative Gain avec scores gradués."""

    if k <= 0:
        raise ValueError("k doit être positif")

    total = 0.0

    for rank, score in enumerate(relevances[:k], start=1):

        gain = (2 ** score) - 1

        total += gain / math.log2(rank + 1)

    return total


def ndcg_at_k(
    ranked_relevances,
    all_relevances,
    k=3
):
    """Normalized Discounted Cumulative Gain."""

    actual_dcg = dcg_at_k(
        ranked_relevances,
        k
    )

    ideal_relevances = sorted(
        all_relevances,
        reverse=True
    )

    ideal_dcg = dcg_at_k(
        ideal_relevances,
        k
    )

    if ideal_dcg == 0:
        return None

    return actual_dcg / ideal_dcg


def evaluate_one_query(
    ranked_chunk_ids,
    relevance_by_chunk,
    k=3
):
    """Calcule les métriques pour une question."""

    ranked_scores = [
        relevance_by_chunk.get(chunk_id, 0)
        for chunk_id in ranked_chunk_ids
    ]

    all_scores = list(relevance_by_chunk.values())

    return {
        f"precision_at_{k}": precision_at_k(
            ranked_scores, k
        ),

        f"recall_at_{k}": recall_at_k(
            ranked_scores, all_scores, k
        ),

        "mrr": reciprocal_rank(ranked_scores),

        f"ndcg_at_{k}": ndcg_at_k(
            ranked_scores,
            all_scores,
            k
        )
    }
