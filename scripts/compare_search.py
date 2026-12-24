import argparse
import time
from pathlib import Path

import pandas as pd

from support_rag.data import load_articles, load_questions
from support_rag.evaluation import ndcg_at_k, recall_at_k
from support_rag.keyword_search import KeywordSearch


def evaluate(search_method, questions):
    recall_scores = []
    ndcg_scores = []
    search_times = []

    search_method.search(questions[0]["question"])  # warm up before timing
    for question in questions:
        start_time = time.perf_counter()
        ranked_article_ids = search_method.search(question["question"])
        search_times.append(time.perf_counter() - start_time)

        recall_scores.append(recall_at_k(ranked_article_ids, question["article_ids"], k=5))
        ndcg_scores.append(ndcg_at_k(ranked_article_ids, question["article_ids"], k=10))

    search_times_in_milliseconds = pd.Series(search_times) * 1000
    return {
        "Recall@5": pd.Series(recall_scores).mean(),
        "nDCG@10": pd.Series(ndcg_scores).mean(),
        "median ms": search_times_in_milliseconds.median(),
        "p95 ms": search_times_in_milliseconds.quantile(0.95),
    }


def build_search_methods(method_names, articles):
    search_methods = {"bm25": KeywordSearch(articles)}

    if "bm25_rm3" in method_names:
        from support_rag.query_expansion import ExpandedKeywordSearch

        search_methods["bm25_rm3"] = ExpandedKeywordSearch(articles)

    if "e5" in method_names or "hybrid" in method_names:
        from support_rag.hybrid_search import HybridSearch
        from support_rag.semantic_search import SemanticSearch

        search_methods["e5"] = SemanticSearch(articles)
        search_methods["hybrid"] = HybridSearch(search_methods["bm25"], search_methods["e5"])

    return {name: search_methods[name] for name in method_names}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", choices=["bm25", "bm25_rm3", "e5", "hybrid"], default=["bm25"])
    parser.add_argument("--split", choices=["development", "final-test"], default="development")
    arguments = parser.parse_args()

    articles = load_articles()
    questions = load_questions(arguments.split)

    results = {}
    for name, search_method in build_search_methods(arguments.methods, articles).items():
        results[name] = evaluate(search_method, questions)

    results_table = pd.DataFrame(results).T.round(3)
    print(results_table)

    Path("results").mkdir(exist_ok=True)
    results_table.to_csv(f"results/search_{arguments.split}.csv", index_label="method")
