"""Stop the build if keyword search gets worse on 50 fixed development questions. No model or API key is needed."""

import random
import sys

from support_rag.data import load_articles, load_development_questions
from support_rag.evaluation import recall_at_k
from support_rag.keyword_search import KeywordSearch

NUMBER_OF_QUESTIONS = 50
EXPECTED_RECALL = 0.41
ALLOWED_DROP = 0.02

if __name__ == "__main__":
    questions = random.Random(0).sample(load_development_questions(), NUMBER_OF_QUESTIONS)
    keyword_search = KeywordSearch(load_articles())
    recall_scores = [
        recall_at_k(keyword_search.search(question["question"]), question["article_ids"], k=5) for question in questions
    ]
    recall = sum(recall_scores) / len(recall_scores)
    print(f"BM25 Recall@5 on {NUMBER_OF_QUESTIONS} questions: {recall:.3f}, expected {EXPECTED_RECALL:.3f}")
    if recall < EXPECTED_RECALL - ALLOWED_DROP:
        sys.exit("Recall@5 fell by more than 2 points.")
