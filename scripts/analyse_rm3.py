"""Check BM25 + RM3 against plain BM25 on the development questions, alone and together with E5."""

from itertools import product

import pandas as pd

from support_rag import query_expansion
from support_rag.data import load_articles, load_development_questions
from support_rag.evaluation import ndcg_at_k, paired_bootstrap_interval, recall_at_k
from support_rag.hybrid_search import reciprocal_rank_fusion
from support_rag.keyword_search import KeywordSearch
from support_rag.semantic_search import SemanticSearch


def score(rankings, questions):
    return pd.DataFrame({
        "Recall@5": [recall_at_k(r, q["article_ids"], k=5) for r, q in zip(rankings, questions)],
        "nDCG@10": [ndcg_at_k(r, q["article_ids"], k=10) for r, q in zip(rankings, questions)],
    })


def set_parameters(articles, terms, weight):
    query_expansion.FEEDBACK_ARTICLES = articles
    query_expansion.FEEDBACK_TERMS = terms
    query_expansion.ORIGINAL_QUESTION_WEIGHT = weight


def describe(name, scores, baseline):
    row = {"variant": name, **scores.mean()}
    for metric in scores:
        low, high = paired_bootstrap_interval(scores[metric], baseline[metric])
        row[f"{metric} difference"] = (scores[metric] - baseline[metric]).mean()
        row[f"{metric} low"], row[f"{metric} high"] = low, high
    return row


if __name__ == "__main__":
    articles = load_articles()
    questions = load_development_questions()
    texts = [question["question"] for question in questions]
    keyword_search = KeywordSearch(articles)
    expanded_search = query_expansion.ExpandedKeywordSearch(articles)
    semantic_search = SemanticSearch(articles)

    plain = [keyword_search.search(text) for text in texts]
    semantic = [semantic_search.search(text) for text in texts]
    plain_scores = score(plain, questions)
    hybrid_scores = score([reciprocal_rank_fusion(pair) for pair in zip(plain, semantic)], questions)

    set_parameters(10, 10, 1.0)
    unchanged = score([expanded_search.search(text) for text in texts], questions)
    print("weight 1 gives plain BM25:", unchanged.mean().round(3).tolist(), plain_scores.mean().round(3).tolist())

    rows = []
    for feedback_articles, terms, weight in product([3, 5, 10], [10, 20], [0.5, 0.7, 0.9]):
        set_parameters(feedback_articles, terms, weight)
        expanded = [expanded_search.search(text) for text in texts]
        name = f"{feedback_articles} articles, {terms} terms, weight {weight}"
        scores = score(expanded, questions)
        rows.append(describe(name, scores, plain_scores))
        if (feedback_articles, terms, weight) == (10, 10, 0.5):
            found = plain_scores["Recall@5"] > 0
            change = scores["Recall@5"] - plain_scores["Recall@5"]
            ndcg_change = scores["nDCG@10"] - plain_scores["nDCG@10"]
            print("nDCG change where BM25 found a correct article in top 5:", round(ndcg_change[found].mean(), 3),
                  "where it did not:", round(ndcg_change[~found].mean(), 3))
            print("Recall@5 better / worse:", (change > 0).sum(), (change < 0).sum())
        fused = [reciprocal_rank_fusion(pair) for pair in zip(expanded, semantic)]
        rows.append(describe("hybrid, " + name, score(fused, questions), hybrid_scores))

    table = pd.DataFrame(rows).round(3)
    print("hybrid with plain BM25:", hybrid_scores.mean().round(3).tolist())
    print(table.to_string(index=False))
    table.to_csv("results/rm3_development.csv", index=False)
