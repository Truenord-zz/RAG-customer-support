import pytest

from support_rag.evaluation import ndcg_at_k, recall_at_k
from support_rag.hybrid_search import reciprocal_rank_fusion
from support_rag.keyword_search import KeywordSearch


def test_recall_counts_only_articles_within_k():
    ranking = ["a", "x", "b"]
    assert recall_at_k(ranking, ["a", "b"], k=2) == 0.5
    assert recall_at_k(ranking, ["a", "b"], k=3) == 1.0


def test_ndcg_rewards_relevant_articles_near_the_top():
    assert ndcg_at_k(["a", "b", "x"], ["a", "b"], k=10) == pytest.approx(1.0)
    assert ndcg_at_k(["x", "a"], ["a"], k=10) == pytest.approx(0.6309, abs=1e-4)
    assert ndcg_at_k(["x", "y"], ["a"], k=10) == 0.0


def test_fusion_prefers_article_found_by_both_methods():
    fused_ranking = reciprocal_rank_fusion([["a", "b"], ["c", "b"]])
    assert fused_ranking[0] == "b"


def test_keyword_search_finds_matching_article():
    articles = [
        {"id": "domain", "contents": "Connect a custom domain to your site"},
        {"id": "refund", "contents": "Request a refund for your premium plan"},
        {"id": "email", "contents": "Set up a business email address"},
    ]
    ranking = KeywordSearch(articles).search("How do I get refunds?", number_of_articles=2)
    assert ranking[0] == "refund"
