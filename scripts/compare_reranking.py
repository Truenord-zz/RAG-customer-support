import argparse
import time
from pathlib import Path

import pandas as pd

from support_rag.data import load_articles, load_questions
from support_rag.evaluation import ndcg_at_k, paired_bootstrap_interval, recall_at_k
from support_rag.keyword_search import KeywordSearch
from support_rag.reranking import LARGE_MODEL_NAME, SMALL_MODEL_NAME, TUNED_MODEL_PATH, RerankedSearch, load_reranker
from support_rag.semantic_search import SemanticSearch

# The final test only measures the number that was chosen on the development questions.
CANDIDATE_COUNTS = {"development": [100, 50, 20], "final-test": [20]}


def evaluate(search_method, questions, use_reranker=True):
    rows = []
    warm_up_questions = questions[:5]
    for question in warm_up_questions + questions:
        start_time = time.perf_counter()
        candidates = search_method.find_candidates(question["question"])
        search_end_time = time.perf_counter()
        if use_reranker:
            ranking = search_method.rerank(question["question"], candidates)
        else:
            ranking = [article_id for article_id, _ in candidates]
        rerank_end_time = time.perf_counter()

        rows.append({
            "recall": recall_at_k(ranking, question["article_ids"], k=5),
            "ndcg": ndcg_at_k(ranking, question["article_ids"], k=10),
            "recall_of_candidates": recall_at_k(ranking, question["article_ids"], k=len(ranking)),
            "search_ms": (search_end_time - start_time) * 1000,
            "rerank_ms": (rerank_end_time - search_end_time) * 1000,
        })
    return pd.DataFrame(rows[len(warm_up_questions):])


def summarize(scores, hybrid_scores, reference_scores):
    summary = {
        "Recall@5": scores["recall"].mean(),
        "nDCG@10": scores["ndcg"].mean(),
        "Recall of candidates": scores["recall_of_candidates"].mean(),
        "search median ms": scores["search_ms"].median(),
        "rerank median ms": scores["rerank_ms"].median(),
        "rerank p95 ms": scores["rerank_ms"].quantile(0.95),
    }
    for name, other_scores in [("hybrid", hybrid_scores), ("large-20", reference_scores)]:
        low, high = paired_bootstrap_interval(scores["recall"], other_scores["recall"])
        summary[f"vs {name}"] = (scores["recall"] - other_scores["recall"]).mean()
        summary[f"vs {name} low"] = low
        summary[f"vs {name} high"] = high
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["development", "final-test"], default="development")
    arguments = parser.parse_args()

    articles = load_articles()
    questions = load_questions(arguments.split)
    keyword_search = KeywordSearch(articles)
    semantic_search = SemanticSearch(articles)

    hybrid = RerankedSearch(keyword_search, semantic_search, reranker=None, number_of_candidates=100)
    scores_by_variant = {"hybrid": evaluate(hybrid, questions, use_reranker=False)}

    for model_label, model_name in [("large", LARGE_MODEL_NAME), ("small", SMALL_MODEL_NAME), ("tuned", TUNED_MODEL_PATH)]:
        reranker = load_reranker(model_name)
        print(f"{model_name} on {reranker.device}")
        for number_of_candidates in CANDIDATE_COUNTS[arguments.split]:
            variant = f"{model_label}-{number_of_candidates}"
            search_method = RerankedSearch(keyword_search, semantic_search, reranker, number_of_candidates)
            scores_by_variant[variant] = evaluate(search_method, questions)
            print(f"{variant}: Recall@5 = {scores_by_variant[variant]['recall'].mean():.3f}", flush=True)
        del reranker

    summaries = {
        variant: summarize(scores, scores_by_variant["hybrid"], scores_by_variant["large-20"])
        for variant, scores in scores_by_variant.items()
    }
    results_table = pd.DataFrame(summaries).T.round(3)
    print(results_table.to_string())

    Path("results").mkdir(exist_ok=True)
    results_table.to_csv(f"results/reranking_{arguments.split}.csv", index_label="variant")
