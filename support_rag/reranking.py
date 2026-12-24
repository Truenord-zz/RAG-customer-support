import logging
from pathlib import Path

import torch
from sentence_transformers import CrossEncoder

from support_rag.hybrid_search import reciprocal_rank_fusion

LARGE_MODEL_NAME = "BAAI/bge-reranker-v2-m3"
SMALL_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"
# Made by scripts/train_reranker.py.
TUNED_MODEL_PATH = "cache/tuned_reranker"
ARTICLES_PER_SEARCH = 100

logger = logging.getLogger(__name__)


def find_small_model():
    """Use the fine-tuned model if it has been trained on this computer, and the original one if not."""
    if Path(TUNED_MODEL_PATH).exists():
        return TUNED_MODEL_PATH
    logger.warning("No fine-tuned re-ranker in %s, so the original small one is used.", TUNED_MODEL_PATH)
    return SMALL_MODEL_NAME


def load_reranker(model_name):
    data_type = torch.float16 if torch.cuda.is_available() else torch.float32
    return CrossEncoder(
        model_name,
        max_length=512,
        # Raw scores, since a sigmoid in half precision rounds the best scores to the same number.
        activation_fn=torch.nn.Identity(),
        model_kwargs={"dtype": data_type},
    )


class RerankedSearch:
    """Hybrid search, where a cross-encoder reorders the candidates by reading their best chunk."""

    def __init__(self, keyword_search, semantic_search, reranker, number_of_candidates):
        self.keyword_search = keyword_search
        self.semantic_search = semantic_search
        self.reranker = reranker
        self.number_of_candidates = number_of_candidates

    def find_candidates(self, question):
        best_chunks = self.semantic_search.best_chunk_by_article(question)
        semantic_ranking = list(best_chunks)[:ARTICLES_PER_SEARCH]
        keyword_ranking = self.keyword_search.search(question, ARTICLES_PER_SEARCH)

        fused_ranking = reciprocal_rank_fusion([keyword_ranking, semantic_ranking])
        # BM25 indexes empty articles too, but they have no chunk to read.
        candidate_ids = [article_id for article_id in fused_ranking if article_id in best_chunks]
        return [(article_id, best_chunks[article_id]) for article_id in candidate_ids[:self.number_of_candidates]]

    def rerank(self, question, candidates):
        question_chunk_pairs = [(question, chunk_text) for _, chunk_text in candidates]
        relevance_scores = self.reranker.predict(question_chunk_pairs, show_progress_bar=False)
        positions_best_first = sorted(range(len(candidates)), key=lambda position: -relevance_scores[position])
        return [candidates[position][0] for position in positions_best_first]

    def search(self, question, number_of_articles=100):
        return self.rerank(question, self.find_candidates(question))[:number_of_articles]
