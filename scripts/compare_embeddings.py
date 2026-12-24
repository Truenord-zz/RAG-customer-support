"""Compare the original and the fine-tuned E5 model on the development questions, alone and in the full search."""

from pathlib import Path

import pandas as pd

from support_rag.data import load_articles, load_development_questions
from support_rag.evaluation import ndcg_at_k, paired_bootstrap_interval, recall_at_k
from support_rag.keyword_search import KeywordSearch
from support_rag.reranking import TUNED_MODEL_PATH as TUNED_RERANKER
from support_rag.reranking import RerankedSearch, load_reranker
from support_rag.semantic_search import MODEL_NAME, TUNED_MODEL_PATH, SemanticSearch


def score(ranking, question):
    correct_ids = question["article_ids"]
    return {
        "Recall@5": recall_at_k(ranking, correct_ids, k=5),
        "Recall@10": recall_at_k(ranking, correct_ids, k=10),
        "Recall@20": recall_at_k(ranking, correct_ids, k=20),
        "nDCG@10": ndcg_at_k(ranking, correct_ids, k=10),
    }


def evaluate(semantic_search, keyword_search, reranker, questions):
    search = RerankedSearch(keyword_search, semantic_search, reranker, number_of_candidates=20)
    rows = {"E5 alone": [], "hybrid": [], "hybrid + re-ranker": []}
    for question in questions:
        candidates = search.find_candidates(question["question"])
        rows["E5 alone"].append(score(semantic_search.search(question["question"]), question))
        rows["hybrid"].append(score([article_id for article_id, _ in candidates], question))
        rows["hybrid + re-ranker"].append(score(search.rerank(question["question"], candidates), question))
    return {stage: pd.DataFrame(scores) for stage, scores in rows.items()}


if __name__ == "__main__":
    articles, questions = load_articles(), load_development_questions()
    keyword_search, reranker = KeywordSearch(articles), load_reranker(TUNED_RERANKER)
    original = evaluate(SemanticSearch(articles, MODEL_NAME), keyword_search, reranker, questions)
    tuned = evaluate(SemanticSearch(articles, TUNED_MODEL_PATH), keyword_search, reranker, questions)

    results = []
    for stage in original:
        for metric in original[stage]:
            before, after = original[stage][metric], tuned[stage][metric]
            low, high = paired_bootstrap_interval(after, before)
            results.append({
                "search": stage, "metric": metric, "original": before.mean(), "fine-tuned": after.mean(),
                "difference": (after - before).mean(), "low": low, "high": high,
            })
    results_table = pd.DataFrame(results).round(3)
    print(results_table.to_string(index=False))
    results_table.to_csv(Path("results/embeddings_development.csv"), index=False)
