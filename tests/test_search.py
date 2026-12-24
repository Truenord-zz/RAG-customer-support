import pytest

from support_rag.chunking import CHUNK_SIZE_IN_TOKENS, OVERLAP_IN_TOKENS, split_into_chunks
from support_rag.evaluation import ndcg_at_k, paired_bootstrap_interval, recall_at_k
from support_rag.hybrid_search import reciprocal_rank_fusion
from support_rag.keyword_search import KeywordSearch
from support_rag.query_expansion import ExpandedKeywordSearch
from support_rag.reranking import RerankedSearch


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


def test_bootstrap_interval_excludes_zero_only_for_a_clear_difference():
    low, high = paired_bootstrap_interval([1.0] * 90 + [0.0] * 10, [0.0] * 100)
    assert 0.8 < low < 0.9 < high < 1.0
    low, high = paired_bootstrap_interval([1.0, 0.0] * 50, [0.0, 1.0] * 50)
    assert low < 0 < high


def test_reranker_reorders_only_the_candidates():
    class FakeKeywordSearch:
        def search(self, question, number_of_articles):
            return ["a", "b", "empty"]

    class FakeSemanticSearch:
        def best_chunk_by_article(self, question):
            return {"a": "short", "b": "a longer chunk", "c": "the longest chunk of all"}

    class LongestTextReranker:
        def predict(self, pairs, show_progress_bar):
            return [len(text) for _, text in pairs]

    def search_with(number_of_candidates):
        return RerankedSearch(
            FakeKeywordSearch(), FakeSemanticSearch(), LongestTextReranker(), number_of_candidates
        ).search("question")

    assert search_with(3) == ["c", "b", "a"]
    assert search_with(2) == ["b", "a"]


def test_every_chunk_starts_with_the_title_once():
    def tokenize_words(text, **_):
        offsets, position = [], 0
        for word in text.split():
            start = text.index(word, position)
            position = start + len(word)
            offsets.append((start, position))
        return {"offset_mapping": offsets}

    words = " ".join(f"word{number}" for number in range(CHUNK_SIZE_IN_TOKENS + 100))
    chunks = split_into_chunks([{"id": "a", "title": "Refunds", "contents": f"Refunds\n{words}"}], tokenize_words)

    assert len(chunks) == 2
    assert all(chunk["text"].startswith("Refunds\n") and chunk["text"].count("Refunds") == 1 for chunk in chunks)
    assert f"word{CHUNK_SIZE_IN_TOKENS - OVERLAP_IN_TOKENS}" in chunks[1]["text"]


def test_expansion_finds_an_article_that_shares_no_word_with_the_question():
    articles = [
        {"id": "refund", "contents": "refund invoice billing"},
        {"id": "billing", "contents": "billing invoice subscription"},
        {"id": "gallery", "contents": "photo gallery layout"},
        {"id": "domain", "contents": "domain name servers"},
    ]
    search = ExpandedKeywordSearch(articles)
    question_weights = {"refund": 1.0}
    expanded = search._expand(question_weights)
    assert sum(expanded.values()) == pytest.approx(1.0)
    assert expanded["refund"] > expanded["billing" if "billing" in expanded else "bill"] > 0
    assert search.search("refund")[:2] == ["refund", "billing"]


def test_expansion_handles_a_question_with_only_unknown_words():
    articles = [{"id": "a", "contents": "refund invoice"}, {"id": "b", "contents": "domain name"}]
    assert len(ExpandedKeywordSearch(articles).search("xyzzy")) == 2


def test_similar_training_questions_are_removed():
    from scripts.train_reranker import remove_similar_questions

    training = [{"question": "How do I connect my domain?"}, {"question": "How do I issue a refund?"}]
    measured = [{"question": "how do i connect my domain"}]
    assert remove_similar_questions(training, measured) == [{"question": "How do I issue a refund?"}]
