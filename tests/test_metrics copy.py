
import pytest

from src.evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    ndcg_at_k
)


def test_precision():

    scores = [3, 0, 2]

    assert precision_at_k(scores, 3) == pytest.approx(2 / 3)


def test_recall():

    retrieved = [3, 0, 2]
    all_scores = [3, 2, 2, 1, 0]

    assert recall_at_k(
        retrieved,
        all_scores,
        3
    ) == pytest.approx(2 / 3)


def test_mrr():

    scores = [0, 3, 2]

    assert reciprocal_rank(scores) == pytest.approx(0.5)


def test_ndcg():

    retrieved = [3, 0, 2]
    all_scores = [3, 2, 2, 1, 0]

    result = ndcg_at_k(
        retrieved,
        all_scores,
        3
    )

    assert 0 <= result <= 1


def test_no_relevant_chunks():

    retrieved = [0, 0, 0]
    all_scores = [0, 0, 0]

    assert recall_at_k(
        retrieved,
        all_scores
    ) is None

    assert ndcg_at_k(
        retrieved,
        all_scores
    ) is None
